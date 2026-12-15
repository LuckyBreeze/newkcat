"""M6 semantic and reaction residual network, cross-fitting and distance gates."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from splits_and_metrics import partition_groups
from model_utils import l2_normalize, split_catapro_features
from model_utils import set_deterministic_seed
from model_utils import ChiralRxnPack, GroupPairBatchSampler


class DecoupledChiralRxnNet(nn.Module):
    """Single-backbone dual-pathway network outputting (y_full, y_sem, delta_rxn)."""

    def __init__(
        self,
        rxn_dim: int,
        sem_sub_dim: int = 768,
        hidden: int = 384,
        bottleneck: int = 192,
        p_drop_prot: float = 0.30,
        p_drop_sem_sub: float = 0.15,
        p_drop_rxn: float = 0.25,
        p_drop_hid: float = 0.25,
    ):
        super().__init__()
        self.prot_enc = nn.Sequential(
            nn.Dropout(p_drop_prot),
            nn.Linear(1024, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
        )
        self.sem_sub_enc = nn.Sequential(
            nn.Dropout(p_drop_sem_sub),
            nn.Linear(sem_sub_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
        )
        self.sem_int_norm = nn.LayerNorm(hidden)
        self.sem_head = nn.Sequential(
            nn.Dropout(p_drop_hid),
            nn.Linear(hidden * 3, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(p_drop_hid),
            nn.Linear(hidden, 1),
        )
        self.sem_skip = nn.Linear(hidden * 2, 1)

        # Bottlenecked chiral & reaction-center differential residual branch
        self.rxn_enc = nn.Sequential(
            nn.Dropout(p_drop_rxn),
            nn.Linear(rxn_dim, bottleneck),
            nn.LayerNorm(bottleneck),
            nn.GELU(),
            nn.Dropout(p_drop_rxn * 0.8),
            nn.Linear(bottleneck, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
        )
        self.rxn_gate = nn.Linear(hidden * 3, hidden)
        nn.init.zeros_(self.rxn_gate.weight)
        nn.init.constant_(self.rxn_gate.bias, -1.0)

        self.rxn_int_norm = nn.LayerNorm(hidden)
        self.rxn_res_out = nn.Linear(hidden, 1)
        nn.init.zeros_(self.rxn_res_out.weight)
        nn.init.zeros_(self.rxn_res_out.bias)
        self.rxn_res_head = nn.Sequential(
            nn.Dropout(p_drop_hid),
            nn.Linear(hidden * 2, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(p_drop_hid),
            self.rxn_res_out,
        )

    def forward(
        self,
        prot: torch.Tensor,
        sub_sem: torch.Tensor,
        rxn_fg: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        he = self.prot_enc(prot)
        hm = self.sem_sub_enc(sub_sem)
        h_sem_int = self.sem_int_norm(he * hm)
        sem_pair = torch.cat([he, hm], dim=-1)
        y_sem = (
            self.sem_head(torch.cat([sem_pair, h_sem_int], dim=-1))
            + 0.20 * self.sem_skip(sem_pair)
        ).squeeze(-1)

        # Detach semantic latents entering fingerprint residual branch so sparse OOD fingerprint
        # bits never warp the smooth ProtT5 + MolT5 semantic representation manifold.
        he_d = he.detach()
        hm_d = hm.detach()
        hr = self.rxn_enc(rxn_fg)
        g = torch.sigmoid(self.rxn_gate(torch.cat([he_d, hm_d, hr], dim=-1)))
        hr_gated = g * hr
        h_rxn_int = self.rxn_int_norm(he_d * hr_gated)
        delta_rxn = self.rxn_res_head(torch.cat([hr_gated, h_rxn_int], dim=-1)).squeeze(-1)
        y_full = y_sem + delta_rxn
        return y_full, y_sem, delta_rxn


class DecoupledFeatureDataset(Dataset):
    def __init__(
        self,
        prot: np.ndarray,
        sub_sem: np.ndarray,
        rxn_fg: np.ndarray,
        y: np.ndarray,
        sub_id: np.ndarray,
        clust_id: np.ndarray,
    ):
        self.prot = torch.from_numpy(prot)
        self.sub_sem = torch.from_numpy(sub_sem)
        self.rxn_fg = torch.from_numpy(rxn_fg)
        self.y = torch.from_numpy(y.astype(np.float32))
        self.sub_id = torch.from_numpy(sub_id.astype(np.int64))
        self.clust_id = torch.from_numpy(clust_id.astype(np.int64))

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int):
        return (
            self.prot[idx],
            self.sub_sem[idx],
            self.rxn_fg[idx],
            self.y[idx],
            self.sub_id[idx],
            self.clust_id[idx],
        )


def build_decoupled_arrays(
    catapro_x: np.ndarray,
    pack: ChiralRxnPack,
    fit_idx: np.ndarray,
) -> tuple[dict[str, np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Fit fold-isolated ProtT5 & MolT5 scalers strictly on fit_idx."""
    prot, molt5, _ = split_catapro_features(catapro_x)
    p_mean = prot[fit_idx].mean(axis=0, keepdims=True)
    p_std = np.maximum(prot[fit_idx].std(axis=0, keepdims=True), 1e-4)
    m_mean = molt5[fit_idx].mean(axis=0, keepdims=True)
    m_std = np.maximum(molt5[fit_idx].std(axis=0, keepdims=True), 1e-4)
    scaler = {"p_mean": p_mean, "p_std": p_std, "m_mean": m_mean, "m_std": m_std}
    return scaler, apply_decoupled_scaler(catapro_x, pack, scaler)


def apply_decoupled_scaler(
    catapro_x: np.ndarray,
    pack: ChiralRxnPack,
    scaler: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    prot, molt5, maccs = split_catapro_features(catapro_x)
    p_norm = np.clip((prot - scaler["p_mean"]) / scaler["p_std"], -10.0, 10.0).astype(np.float32)
    m_norm = np.clip((molt5 - scaler["m_mean"]) / scaler["m_std"], -10.0, 10.0).astype(np.float32)
    maccs_f = (maccs > 0.5).astype(np.float32)
    rxn_fg = np.hstack([
        0.5 * pack.chiral_sub_1024,
        0.5 * pack.co_react_1024,
        0.5 * pack.rxn_diff_1024,
        maccs_f,
        pack.rxn_meta,
    ]).astype(np.float32)
    return p_norm, m_norm, rxn_fg


def train_one_decoupled_net(
    tr_arrays: tuple[np.ndarray, np.ndarray, np.ndarray],
    y_all: np.ndarray,
    sub_int: np.ndarray,
    clust_int: np.ndarray,
    fit_idx: np.ndarray,
    es_idx: np.ndarray,
    seed: int,
    device: str,
    batch_size: int = 128,
    max_epochs: int = 70,
    patience: int = 15,
    pair_lambda: float = 0.25,
    sem_aux_weight: float = 0.35,
    res_l2_weight: float = 0.02,
) -> tuple[DecoupledChiralRxnNet, dict[str, Any]]:
    set_deterministic_seed(seed)
    p_all, m_all, r_all = tr_arrays
    ds_fit = DecoupledFeatureDataset(
        p_all[fit_idx], m_all[fit_idx], r_all[fit_idx],
        y_all[fit_idx], sub_int[fit_idx], clust_int[fit_idx],
    )
    sampler = GroupPairBatchSampler(sub_int[fit_idx], clust_int[fit_idx], batch_size=batch_size, seed=seed)
    loader_fit = DataLoader(ds_fit, batch_sampler=sampler, num_workers=0, pin_memory=device.startswith("cuda"))

    p_es_t = torch.from_numpy(p_all[es_idx]).to(device)
    m_es_t = torch.from_numpy(m_all[es_idx]).to(device)
    r_es_t = torch.from_numpy(r_all[es_idx]).to(device)
    y_es_np = y_all[es_idx]

    model = DecoupledChiralRxnNet(rxn_dim=r_all.shape[1], sem_sub_dim=m_all.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=2e-2)
    warmup_ep = 5

    def lr_lambda(ep: int) -> float:
        if ep < warmup_ep:
            return float(ep + 1) / float(warmup_ep)
        prog = float(ep - warmup_ep) / float(max(max_epochs - warmup_ep, 1))
        return 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    mse_fn = nn.MSELoss()
    huber_fn = nn.SmoothL1Loss(beta=0.5)

    top_ckpts: list[tuple[float, int, dict[str, torch.Tensor]]] = []
    best_score = float("inf")
    stale = 0

    for ep in range(max_epochs):
        model.train()
        for bp, bm, br, by, bsub, bcl in loader_fit:
            bp = bp.to(device)
            bm = bm.to(device)
            br = br.to(device)
            by = by.to(device)
            y_full, y_sem, delta_rxn = model(bp, bm, br)

            loss = (
                mse_fn(y_full, by)
                + sem_aux_weight * mse_fn(y_sem, by)
                + res_l2_weight * torch.mean(delta_rxn * delta_rxn)
            )
            if pair_lambda > 0.0 and len(by) >= 4:
                bsub_d = bsub.to(device)
                bcl_d = bcl.to(device)
                same_group = (bsub_d[:, None] == bsub_d[None, :]) | (bcl_d[:, None] == bcl_d[None, :])
                tri = torch.triu(same_group, diagonal=1)
                pi, pj = torch.where(tri)
                if len(pi) > 0:
                    if len(pi) > 512:
                        perm = torch.randperm(len(pi), device=device)[:512]
                        pi, pj = pi[perm], pj[perm]
                    loss = loss + pair_lambda * huber_fn(y_full[pi] - y_full[pj], by[pi] - by[pj])

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            es_full, es_sem, _ = model(p_es_t, m_es_t, r_es_t)
            es_full_np = es_full.cpu().numpy().astype(np.float64)
            es_sem_np = es_sem.cpu().numpy().astype(np.float64)
        rmse_full = float(np.sqrt(np.mean(np.square(es_full_np - y_es_np))))
        rmse_sem = float(np.sqrt(np.mean(np.square(es_sem_np - y_es_np))))
        es_score = 0.80 * rmse_full + 0.20 * rmse_sem

        state_copy = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        top_ckpts.append((es_score, ep, state_copy))
        top_ckpts.sort(key=lambda x: x[0])
        if len(top_ckpts) > 3:
            top_ckpts.pop()

        if es_score < best_score - 1e-4:
            best_score = es_score
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break

    soup_state: dict[str, torch.Tensor] = {}
    for k in top_ckpts[0][2]:
        soup_state[k] = torch.mean(
            torch.stack([c[2][k].float() for c in top_ckpts], dim=0), dim=0
        ).to(top_ckpts[0][2][k].dtype)

    model.load_state_dict(soup_state, strict=True)
    model.eval()
    with torch.no_grad():
        s_full, s_sem, _ = model(p_es_t, m_es_t, r_es_t)
        s_full_np = s_full.cpu().numpy().astype(np.float64)
        s_sem_np = s_sem.cpu().numpy().astype(np.float64)
    soup_score = 0.80 * float(np.sqrt(np.mean(np.square(s_full_np - y_es_np)))) + 0.20 * float(
        np.sqrt(np.mean(np.square(s_sem_np - y_es_np)))
    )

    if soup_score <= top_ckpts[0][0]:
        chosen_score = soup_score
        chosen_mode = "top3_soup"
    else:
        model.load_state_dict(top_ckpts[0][2], strict=True)
        model.eval()
        chosen_score = top_ckpts[0][0]
        chosen_mode = "best_single"

    return model, {"best_es_score": chosen_score, "best_epoch": top_ckpts[0][1], "ckpt_mode": chosen_mode}


@torch.no_grad()
def predict_decoupled_net(
    model: DecoupledChiralRxnNet,
    arrays: tuple[np.ndarray, np.ndarray, np.ndarray],
    indices: np.ndarray | None,
    device: str,
    batch_size: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (pred_full [N], pred_sem [N]) in float64."""
    model.eval()
    p_all, m_all, r_all = arrays
    if indices is not None:
        p_all = p_all[indices]
        m_all = m_all[indices]
        r_all = r_all[indices]
    n = len(p_all)
    pred_full = np.empty(n, dtype=np.float64)
    pred_sem = np.empty(n, dtype=np.float64)
    for st in range(0, n, batch_size):
        ed = min(st + batch_size, n)
        bp = torch.from_numpy(p_all[st:ed]).to(device)
        bm = torch.from_numpy(m_all[st:ed]).to(device)
        br = torch.from_numpy(r_all[st:ed]).to(device)
        yf, ys, _ = model(bp, bm, br)
        pred_full[st:ed] = yf.cpu().numpy().astype(np.float64)
        pred_sem[st:ed] = ys.cpu().numpy().astype(np.float64)
    return pred_full, pred_sem


def run_2x5fold_decoupled(
    tr_x: np.ndarray,
    tr_pack: ChiralRxnPack,
    tr_y: np.ndarray,
    te_x: np.ndarray,
    te_pack: ChiralRxnPack,
    iso_groups: list[str],
    sub_int: np.ndarray,
    clust_int: np.ndarray,
    seed: int,
    device: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """2x5-fold cross-fitting of ONE DecoupledChiralRxnNet architecture.

    Returns (oof_full, oof_sem, te_full, te_sem).
    """
    n_tr = len(tr_y)
    oof_full_reps = np.full((2, n_tr), np.nan, dtype=np.float64)
    oof_sem_reps = np.full((2, n_tr), np.nan, dtype=np.float64)
    te_full_list: list[np.ndarray] = []
    te_sem_list: list[np.ndarray] = []
    all_pos = np.arange(n_tr, dtype=np.int64)

    for rep in range(2):
        rep_folds = partition_groups(iso_groups, [0.20] * 5, seed=seed + 5050 + rep * 313)
        for fold_k in range(5):
            h_idx = rep_folds[fold_k]
            hold_mask = np.zeros(n_tr, dtype=bool)
            hold_mask[h_idx] = True
            rem_pos = all_pos[~hold_mask]
            rem_groups = [iso_groups[i] for i in rem_pos]
            loc_fit, loc_es = partition_groups(rem_groups, [0.90, 0.10], seed=seed + 7000 + rep * 97 + fold_k)
            fit_idx = rem_pos[loc_fit]
            es_idx = rem_pos[loc_es]

            scaler, tr_arrays = build_decoupled_arrays(tr_x, tr_pack, fit_idx)
            te_arrays = apply_decoupled_scaler(te_x, te_pack, scaler)

            mdl, _ = train_one_decoupled_net(
                tr_arrays, tr_y, sub_int, clust_int,
                fit_idx=fit_idx, es_idx=es_idx,
                seed=seed + 100 + rep * 50 + fold_k, device=device,
            )
            of_f, of_s = predict_decoupled_net(mdl, tr_arrays, h_idx, device)
            te_f, te_s = predict_decoupled_net(mdl, te_arrays, None, device)
            oof_full_reps[rep, h_idx] = of_f
            oof_sem_reps[rep, h_idx] = of_s
            te_full_list.append(te_f)
            te_sem_list.append(te_s)

    assert np.isfinite(oof_full_reps).all() and np.isfinite(oof_sem_reps).all()
    return (
        np.mean(oof_full_reps, axis=0),
        np.mean(oof_sem_reps, axis=0),
        np.mean(np.stack(te_full_list, axis=0), axis=0),
        np.mean(np.stack(te_sem_list, axis=0), axis=0),
    )


# ==============================================================================
# 2D Distribution-Shift Coordinates & Monotonic Continuous OOD Gate
# ==============================================================================

def compute_2d_ood_distances(
    tr_rows: list[dict[str, Any]],
    tr_x: np.ndarray,
    te_rows: list[dict[str, Any]],
    te_x: np.ndarray,
    folds5: list[np.ndarray],
    lmo_seed: int = 20261209,
) -> dict[str, np.ndarray]:
    """Compute exact deduplicated 2D OOD distances (ProtT5 cosine + MolT5/MACCS chemical) using training references."""
    n_tr = len(tr_rows)
    all_seqs = [str(r["sequence"]).strip() for r in tr_rows] + [str(r["sequence"]).strip() for r in te_rows]
    all_subs = [str(r["substrate"]).strip() for r in tr_rows] + [str(r["substrate"]).strip() for r in te_rows]
    p_codes, _ = pd.factorize(pd.Series(all_seqs), sort=True)
    m_codes, _ = pd.factorize(pd.Series(all_subs), sort=True)
    tr_p, te_p = p_codes[:n_tr], p_codes[n_tr:]
    tr_m, te_m = m_codes[:n_tr], m_codes[n_tr:]

    x_cat = np.vstack([tr_x, te_x])
    _, p_rep = np.unique(p_codes, return_index=True)
    _, m_rep = np.unique(m_codes, return_index=True)
    prot_u = l2_normalize(x_cat[p_rep, :1024].astype(np.float64)).astype(np.float32)
    mol_u = l2_normalize(x_cat[m_rep, 1024:1792].astype(np.float64)).astype(np.float32)
    mac_u = (x_cat[m_rep, 1792:] > 0.5).astype(np.float32)
    mac_pop = mac_u.sum(axis=1)

    def min_prot(q_c: np.ndarray, b_c: np.ndarray) -> np.ndarray:
        ub = np.unique(b_c)
        in_b = np.zeros(len(prot_u), dtype=bool)
        in_b[ub] = True
        uq, inv = np.unique(q_c, return_inverse=True)
        d_uq = np.zeros(len(uq), dtype=np.float64)
        miss = ~in_b[uq]
        if miss.any():
            qm = uq[miss]
            sim = prot_u[qm] @ prot_u[ub].T
            d_uq[miss] = np.clip(1.0 - sim.max(axis=1).astype(np.float64), 0.0, 2.0)
        return d_uq[inv]

    def min_chem(q_c: np.ndarray, b_c: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ub = np.unique(b_c)
        in_b = np.zeros(len(mol_u), dtype=bool)
        in_b[ub] = True
        uq, inv = np.unique(q_c, return_inverse=True)
        dm_uq = np.zeros(len(uq), dtype=np.float64)
        dt_uq = np.zeros(len(uq), dtype=np.float64)
        dc_uq = np.zeros(len(uq), dtype=np.float64)
        miss = ~in_b[uq]
        if miss.any():
            qm = uq[miss]
            dm_mat = 0.5 * np.clip(1.0 - (mol_u[qm] @ mol_u[ub].T).astype(np.float64), 0.0, 2.0)
            inter = (mac_u[qm] @ mac_u[ub].T).astype(np.float64)
            union = mac_pop[qm, None].astype(np.float64) + mac_pop[None, ub].astype(np.float64) - inter
            dt_mat = np.where(union > 0.0, np.clip(1.0 - inter / np.maximum(union, 1e-12), 0.0, 1.0), 1.0)
            dm_uq[miss] = dm_mat.min(axis=1)
            dt_uq[miss] = dt_mat.min(axis=1)
            dc_uq[miss] = (0.5 * dm_mat + 0.5 * dt_mat).min(axis=1)
        return dm_uq[inv], dt_uq[inv], dc_uq[inv]

    de_oof = np.empty(n_tr, dtype=np.float64)
    dm_oof = np.empty(n_tr, dtype=np.float64)
    dt_oof = np.empty(n_tr, dtype=np.float64)
    dc_oof = np.empty(n_tr, dtype=np.float64)
    fid = np.empty(n_tr, dtype=np.int8)
    for k, h_idx in enumerate(folds5):
        hm = np.zeros(n_tr, dtype=bool)
        hm[h_idx] = True
        fid[h_idx] = k
        de_oof[h_idx] = min_prot(tr_p[h_idx], tr_p[~hm])
        dm_oof[h_idx], dt_oof[h_idx], dc_oof[h_idx] = min_chem(tr_m[h_idx], tr_m[~hm])

    # Substrate-isolated 5-fold distances inside train.csv so chemical OOD slope is observable in all splits
    mol_folds = partition_groups([f"mol::{int(x)}" for x in tr_m], [0.20] * 5, seed=lmo_seed)
    dt_lmo = np.empty(n_tr, dtype=np.float64)
    dc_lmo = np.empty(n_tr, dtype=np.float64)
    for h_idx in mol_folds:
        hm = np.zeros(n_tr, dtype=bool)
        hm[h_idx] = True
        _, dt_lmo[h_idx], dc_lmo[h_idx] = min_chem(tr_m[h_idx], tr_m[~hm])

    de_te = min_prot(te_p, tr_p)
    dm_te, dt_te, dc_te = min_chem(te_m, tr_m)
    return {
        "fid": fid,
        "de_oof": de_oof,
        "dm_oof": dm_oof,
        "dt_oof": dt_oof,
        "dc_oof": dc_oof,
        "dt_lmo": dt_lmo,
        "dc_lmo": dc_lmo,
        "de_te": de_te,
        "dm_te": dm_te,
        "dt_te": dt_te,
        "dc_te": dc_te,
    }


def _softmax3(Z: np.ndarray) -> np.ndarray:
    Zm = Z - Z.max(axis=1, keepdims=True)
    E = np.exp(Zm)
    return E / E.sum(axis=1, keepdims=True)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def build_2d_gate_features(de: np.ndarray, dc: np.ndarray, dt: np.ndarray, F: np.ndarray) -> np.ndarray:
    pe_near = de / (de + 0.015)
    pe_far = de / (de + 0.080)
    pc = np.maximum(dc / (dc + 0.12), dt / (dt + 0.30))
    dis_sem_rxn = np.abs(F[:, 0] - F[:, 1])
    pd_sr = pc * (dis_sem_rxn / (dis_sem_rxn + 0.50))
    return np.column_stack([np.ones(len(de)), pe_near, pe_far, pc, pd_sr])


def _unpack_tri_logits(Xi: np.ndarray, p: np.ndarray) -> np.ndarray:
    u0, v0, uef, ven, vef, uc, udis, wen, wef, wc = p
    pen, pef, pci, pdi = Xi[:, 1], Xi[:, 2], Xi[:, 3], Xi[:, 4]
    z_sem = u0 + uef * pef + uc * pci + udis * pdi
    z_rxn = v0 + ven * pen + vef * pef
    z_et = -wen * pen - wef * pef - wc * pci
    return np.column_stack([z_sem, z_rxn, z_et])


def fit_m6_tri2d_gate(
    tr_y: np.ndarray,
    F_oof: np.ndarray,
    F_te: np.ndarray,
    dists: dict[str, np.ndarray],
    pathway_names: list[str],
    steps: int = 15,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Fit 3-pathway [Semantic, ChiralRxn, ExtraTrees] 2D monotonic OOD gate on train OOF."""
    de_o = dists["de_oof"]
    dc_j = np.maximum(dists["dc_oof"], dists["dc_lmo"])
    dt_j = np.maximum(dists["dt_oof"], dists["dt_lmo"])
    fid = dists["fid"]

    X = build_2d_gate_features(de_o, dc_j, dt_j, F_oof)
    prior = np.array([-1.25, -0.45, 0.30, 0.55, 0.60, 1.35, 0.65, 0.65, 0.50, 0.95], dtype=np.float64)
    reg_vec = np.array([0.008, 0.004, 0.05, 0.04, 0.04, 0.08, 0.08, 0.04, 0.04, 0.08], dtype=np.float64)
    R_mat = np.diag(reg_vec + 1e-4)

    def solve_sub(idx: np.ndarray) -> np.ndarray:
        Xi, yi, Fi = X[idx], tr_y[idx], F_oof[idx]
        pen, pef, pci, pdi = Xi[:, 1], Xi[:, 2], Xi[:, 3], Xi[:, 4]
        p = prior.copy()
        n = float(len(yi))
        for _ in range(steps):
            W = _softmax3(_unpack_tri_logits(Xi, p))
            pred = (W * Fi).sum(axis=1)
            err = pred - yi
            gZ = W * (Fi - pred[:, None])
            J = np.column_stack([
                gZ[:, 0], gZ[:, 1], gZ[:, 0] * pef,
                gZ[:, 1] * pen, gZ[:, 1] * pef,
                gZ[:, 0] * pci, gZ[:, 0] * pdi,
                -gZ[:, 2] * pen, -gZ[:, 2] * pef, -gZ[:, 2] * pci,
            ])
            grad = (2.0 / n) * (J.T @ err) + reg_vec * (p - prior)
            H = (2.0 / n) * (J.T @ J) + R_mat
            p = p - 0.75 * np.linalg.solve(H, grad)
            p[2:] = np.maximum(0.0, p[2:])
        return p

    nested_oof = np.empty_like(tr_y)
    for k in range(5):
        va = (fid == k)
        pk = solve_sub(~va)
        nested_oof[va] = (_softmax3(_unpack_tri_logits(X[va], pk)) * F_oof[va]).sum(axis=1)

    oof_prior = (_softmax3(_unpack_tri_logits(X, prior)) * F_oof).sum(axis=1)
    mse_nested = float(np.mean((nested_oof - tr_y) ** 2))
    mse_prior = float(np.mean((oof_prior - tr_y) ** 2))
    p_final = solve_sub(np.ones(len(tr_y), dtype=bool))
    shrunk = False
    if mse_nested > mse_prior:
        p_final = 0.5 * p_final + 0.5 * prior
        shrunk = True

    W_oof = _softmax3(_unpack_tri_logits(X, p_final))
    pred_oof = (W_oof * F_oof).sum(axis=1)

    X_te = build_2d_gate_features(dists["de_te"], dists["dc_te"], dists["dt_te"], F_te)
    W_te = _softmax3(_unpack_tri_logits(X_te, p_final))
    pred_te = (W_te * F_te).sum(axis=1)

    info = {
        "pathways": pathway_names,
        "nested_oof_rmse": math.sqrt(mse_nested),
        "prior_oof_rmse": math.sqrt(mse_prior),
        "shrunk_to_prior": shrunk,
        "params": [round(float(v), 5) for v in p_final],
        "mean_test_weights": [round(float(v), 4) for v in W_te.mean(axis=0)],
        "min_test_weights": [round(float(v), 4) for v in W_te.min(axis=0)],
        "max_test_weights": [round(float(v), 4) for v in W_te.max(axis=0)],
    }
    return pred_oof, pred_te, W_te, info


def fit_m6_neural_chem2d_gate(
    tr_y: np.ndarray,
    sem_oof: np.ndarray,
    full_oof: np.ndarray,
    sem_te: np.ndarray,
    full_te: np.ndarray,
    dists: dict[str, np.ndarray],
    steps: int = 15,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Pure single-network 2D gate (0 trees): attenuates delta_rxn = full - sem under chemical OOD."""
    dc_j = np.maximum(dists["dc_oof"], dists["dc_lmo"])
    dt_j = np.maximum(dists["dt_oof"], dists["dt_lmo"])
    pc_o = np.maximum(dc_j / (dc_j + 0.12), dt_j / (dt_j + 0.30))
    pe_o = dists["de_oof"] / (dists["de_oof"] + 0.080)
    dis_o = np.abs(full_oof - sem_oof) / (np.abs(full_oof - sem_oof) + 0.50)
    # w_sem = sigmoid(b0 + b1*pc + b2*(pc*dis) + b3*pe), b1,b2 >= 0 -> smooth semantic weight rises with chem OOD
    X = np.column_stack([np.ones_like(tr_y), pc_o, pc_o * dis_o, pe_o])
    prior = np.array([-1.40, 1.40, 0.80, 0.15], dtype=np.float64)
    reg_vec = np.array([0.01, 0.06, 0.06, 0.04], dtype=np.float64)
    R_mat = np.diag(reg_vec + 1e-4)
    fid = dists["fid"]

    def solve_sub(idx: np.ndarray) -> np.ndarray:
        Xi, yi = X[idx], tr_y[idx]
        fi = full_oof[idx]
        diff = sem_oof[idx] - fi
        b = prior.copy()
        n = float(len(yi))
        for _ in range(steps):
            w = _sigmoid(Xi @ b)
            err = (fi + w * diff) - yi
            Js = Xi * (diff * w * (1.0 - w))[:, None]
            grad = (2.0 / n) * (Js.T @ err) + reg_vec * (b - prior)
            H = (2.0 / n) * (Js.T @ Js) + R_mat
            b = b - 0.75 * np.linalg.solve(H, grad)
            b[1:3] = np.maximum(0.0, b[1:3])
        return b

    nested_oof = np.empty_like(tr_y)
    for k in range(5):
        va = (fid == k)
        bk = solve_sub(~va)
        wk = _sigmoid(X[va] @ bk)
        nested_oof[va] = full_oof[va] + wk * (sem_oof[va] - full_oof[va])

    b_final = solve_sub(np.ones(len(tr_y), dtype=bool))
    w_oof = _sigmoid(X @ b_final)
    pred_oof = full_oof + w_oof * (sem_oof - full_oof)

    pc_t = np.maximum(dists["dc_te"] / (dists["dc_te"] + 0.12), dists["dt_te"] / (dists["dt_te"] + 0.30))
    pe_t = dists["de_te"] / (dists["de_te"] + 0.080)
    dis_t = np.abs(full_te - sem_te) / (np.abs(full_te - sem_te) + 0.50)
    Xt = np.column_stack([np.ones_like(sem_te), pc_t, pc_t * dis_t, pe_t])
    w_te = _sigmoid(Xt @ b_final)
    pred_te = full_te + w_te * (sem_te - full_te)
    info = {
        "nested_oof_rmse": float(np.sqrt(np.mean((nested_oof - tr_y) ** 2))),
        "params": [round(float(v), 5) for v in b_final],
        "mean_sem_share_test": round(float(w_te.mean()), 4),
        "max_sem_share_test": round(float(w_te.max()), 4),
    }
    return pred_oof, pred_te, info
