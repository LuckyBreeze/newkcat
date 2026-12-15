"""M7 dual-view network, cross-fitting, residual memory and uncertainty gates."""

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


class RxnOperatorDualViewNet(nn.Module):
    """Dual-foundation reaction-operator FiLM network with heteroscedastic uncertainty."""

    def __init__(
        self,
        rxn_op_dim: int = 2054,
        stereo_dim: int = 1191,
        esm_dim: int = 2560,
        molt5_dim: int = 768,
        smitrfm_dim: int = 1024,
        hidden: int = 384,
        bottleneck: int = 192,
        p_drop_enz: float = 0.28,
        p_drop_sub: float = 0.15,
        p_view_drop: float = 0.15,
        p_drop_rxn: float = 0.25,
        p_drop_hid: float = 0.25,
    ):
        super().__init__()
        self.p_view_drop = p_view_drop

        # 1. Dual-foundation enzyme encoder (ProtT5-XL + ESM-2 mean/std)
        self.prot_enc = nn.Sequential(
            nn.Dropout(p_drop_enz),
            nn.Linear(1024, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
        )
        self.esm_enc = nn.Sequential(
            nn.Dropout(p_drop_enz + 0.05),
            nn.Linear(esm_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
        )
        self.enz_view_gate = nn.Linear(hidden * 2, hidden)
        self.enz_fuse_proj = nn.Linear(hidden * 2, hidden)
        self.enz_fuse_norm = nn.LayerNorm(hidden)

        # 2. Dual-foundation semantic substrate encoder (MolT5 + SMILES-Transformer)
        self.molt5_enc = nn.Sequential(
            nn.Dropout(p_drop_sub),
            nn.Linear(molt5_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
        )
        self.smitrfm_enc = nn.Sequential(
            nn.Dropout(p_drop_sub),
            nn.Linear(smitrfm_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
        )
        self.sub_view_gate = nn.Linear(hidden * 2, hidden)
        self.sub_fuse_proj = nn.Linear(hidden * 2, hidden)
        self.sub_fuse_norm = nn.LayerNorm(hidden)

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

        # 3. Catalytic Reaction-Operator FiLM Conditioning on live enzyme latent
        self.rxn_op_enc = nn.Sequential(
            nn.Dropout(p_drop_rxn),
            nn.Linear(rxn_op_dim, bottleneck),
            nn.LayerNorm(bottleneck),
            nn.GELU(),
            nn.Dropout(p_drop_rxn * 0.8),
            nn.Linear(bottleneck, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
        )
        self.rxn_film = nn.Linear(hidden * 2, hidden * 2)
        nn.init.zeros_(self.rxn_film.weight)
        nn.init.zeros_(self.rxn_film.bias)
        self.rxn_film_norm = nn.LayerNorm(hidden)

        self.op_sub_norm = nn.LayerNorm(hidden)
        self.op_tr_norm = nn.LayerNorm(hidden)
        self.op_res_out = nn.Linear(hidden, 1)
        nn.init.zeros_(self.op_res_out.weight)
        nn.init.zeros_(self.op_res_out.bias)
        self.op_res_head = nn.Sequential(
            nn.Dropout(p_drop_hid),
            nn.Linear(hidden * 4, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(p_drop_hid),
            self.op_res_out,
        )

        # 4. Asymmetric detached stereochemical substructure residual branch
        self.stereo_enc = nn.Sequential(
            nn.Dropout(p_drop_rxn),
            nn.Linear(stereo_dim, bottleneck),
            nn.LayerNorm(bottleneck),
            nn.GELU(),
            nn.Dropout(p_drop_rxn * 0.8),
            nn.Linear(bottleneck, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
        )
        self.stereo_gate = nn.Linear(hidden * 3, hidden)
        nn.init.zeros_(self.stereo_gate.weight)
        nn.init.constant_(self.stereo_gate.bias, -1.2)
        self.stereo_int_norm = nn.LayerNorm(hidden)
        self.stereo_res_out = nn.Linear(hidden, 1)
        nn.init.zeros_(self.stereo_res_out.weight)
        nn.init.zeros_(self.stereo_res_out.bias)
        self.stereo_res_head = nn.Sequential(
            nn.Dropout(p_drop_hid),
            nn.Linear(hidden * 2, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(p_drop_hid),
            self.stereo_res_out,
        )

        # 5. Heteroscedastic aleatoric log-variance head
        self.unc_head = nn.Sequential(
            nn.Linear(hidden * 4, bottleneck),
            nn.LayerNorm(bottleneck),
            nn.GELU(),
            nn.Linear(bottleneck, 1),
        )

    def forward(
        self,
        prot: torch.Tensor,
        esm_stats: torch.Tensor,
        molt5: torch.Tensor,
        smi_trfm: torch.Tensor,
        rxn_op: torch.Tensor,
        stereo_fg: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # Enzyme dual-foundation fusion
        hp = self.prot_enc(prot)
        hes = self.esm_enc(esm_stats)
        e_cat = torch.cat([hp, hes], dim=-1)
        ge = torch.sigmoid(self.enz_view_gate(e_cat))
        he = self.enz_fuse_norm(ge * hp + (1.0 - ge) * hes + 0.25 * self.enz_fuse_proj(e_cat))

        # Substrate dual-foundation fusion with stochastic cross-view dropout
        hm1 = self.molt5_enc(molt5)
        hm2 = self.smitrfm_enc(smi_trfm)
        if self.training and self.p_view_drop > 0.0:
            u = torch.rand((hm1.shape[0], 1), device=hm1.device)
            drop1 = (u < self.p_view_drop).float()
            drop2 = ((u >= self.p_view_drop) & (u < 2.0 * self.p_view_drop)).float()
            hm1 = hm1 * (1.0 - drop1) + hm2.detach() * drop1
            hm2 = hm2 * (1.0 - drop2) + hm1.detach() * drop2
        m_cat = torch.cat([hm1, hm2], dim=-1)
        gm = torch.sigmoid(self.sub_view_gate(m_cat))
        hm = self.sub_fuse_norm(gm * hm1 + (1.0 - gm) * hm2 + 0.25 * self.sub_fuse_proj(m_cat))

        # Smooth semantic baseline
        h_sem_int = self.sem_int_norm(he * hm)
        sem_pair = torch.cat([he, hm], dim=-1)
        y_sem = (
            self.sem_head(torch.cat([sem_pair, h_sem_int], dim=-1))
            + 0.20 * self.sem_skip(sem_pair)
        ).squeeze(-1)

        # Reaction-Operator FiLM conditioning on live enzyme representation
        t_rxn = self.rxn_op_enc(rxn_op)
        gamma_e, beta_e = torch.chunk(self.rxn_film(torch.cat([t_rxn, he], dim=-1)), 2, dim=-1)
        he_cat = self.rxn_film_norm(he * (1.0 + 0.5 * torch.tanh(gamma_e)) + 0.5 * beta_e)

        # Asymmetric stop-gradient: protect substrate manifold while letting reaction operator adapt enzyme
        hm_d = hm.detach()
        h_op_sub = self.op_sub_norm(he_cat * hm_d)
        h_op_tr = self.op_tr_norm(he_cat * t_rxn)
        delta_op = self.op_res_head(torch.cat([he_cat - he, t_rxn, h_op_sub, h_op_tr], dim=-1)).squeeze(-1)
        y_rxnop = y_sem + delta_op

        # Stereochemical substructure residual (fully detached from semantic & enzyme manifolds)
        he_cd = he_cat.detach()
        hst = self.stereo_enc(stereo_fg)
        gst = torch.sigmoid(self.stereo_gate(torch.cat([he_cd, hm_d, hst], dim=-1)))
        hst_g = gst * hst
        delta_stereo = self.stereo_res_head(
            torch.cat([hst_g, self.stereo_int_norm(he_cd * hst_g)], dim=-1)
        ).squeeze(-1)
        y_full = y_rxnop + delta_stereo

        log_var = torch.clamp(
            self.unc_head(torch.cat([he_cd, hm_d, t_rxn.detach(), hst_g.detach()], dim=-1)).squeeze(-1),
            -3.0,
            2.5,
        )
        return y_full, y_rxnop, y_sem, delta_op, delta_stereo, log_var


class M7FeatureDataset(Dataset):
    def __init__(
        self,
        arrays: tuple[np.ndarray, ...],
        indices: np.ndarray,
        y: np.ndarray,
        sub_id: np.ndarray,
        clust_id: np.ndarray,
    ):
        p, e, m, s, ro, sf = arrays
        self.prot = torch.from_numpy(p[indices])
        self.esm = torch.from_numpy(e[indices])
        self.molt5 = torch.from_numpy(m[indices])
        self.smi = torch.from_numpy(s[indices])
        self.rxn_op = torch.from_numpy(ro[indices])
        self.stereo = torch.from_numpy(sf[indices])
        self.y = torch.from_numpy(y[indices].astype(np.float32))
        self.sub_id = torch.from_numpy(sub_id[indices].astype(np.int64))
        self.clust_id = torch.from_numpy(clust_id[indices].astype(np.int64))

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int):
        return (
            self.prot[idx],
            self.esm[idx],
            self.molt5[idx],
            self.smi[idx],
            self.rxn_op[idx],
            self.stereo[idx],
            self.y[idx],
            self.sub_id[idx],
            self.clust_id[idx],
        )


def build_m7_arrays(
    catapro_x: np.ndarray,
    esm_mean: np.ndarray,
    esm_std: np.ndarray,
    smi_trfm: np.ndarray,
    pack: ChiralRxnPack,
    fit_idx: np.ndarray,
) -> tuple[dict[str, np.ndarray], tuple[np.ndarray, ...]]:
    """Fit fold-isolated multi-foundation scalers strictly on fit_idx."""
    prot, molt5, _ = split_catapro_features(catapro_x)
    esm_cat = np.hstack([esm_mean, esm_std]).astype(np.float32)

    def _stat(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mu = mat[fit_idx].mean(axis=0, keepdims=True).astype(np.float32)
        sd = np.maximum(mat[fit_idx].std(axis=0, keepdims=True), 1e-4).astype(np.float32)
        return mu, sd

    p_mu, p_sd = _stat(prot)
    e_mu, e_sd = _stat(esm_cat)
    m_mu, m_sd = _stat(molt5)
    s_mu, s_sd = _stat(smi_trfm)
    scaler = {
        "p_mu": p_mu, "p_sd": p_sd,
        "e_mu": e_mu, "e_sd": e_sd,
        "m_mu": m_mu, "m_sd": m_sd,
        "s_mu": s_mu, "s_sd": s_sd,
    }
    return scaler, apply_m7_scaler(catapro_x, esm_mean, esm_std, smi_trfm, pack, scaler)


def apply_m7_scaler(
    catapro_x: np.ndarray,
    esm_mean: np.ndarray,
    esm_std: np.ndarray,
    smi_trfm: np.ndarray,
    pack: ChiralRxnPack,
    scaler: dict[str, np.ndarray],
) -> tuple[np.ndarray, ...]:
    prot, molt5, maccs = split_catapro_features(catapro_x)
    esm_cat = np.hstack([esm_mean, esm_std]).astype(np.float32)
    p_norm = np.clip((prot - scaler["p_mu"]) / scaler["p_sd"], -10.0, 10.0).astype(np.float32)
    e_norm = np.clip((esm_cat - scaler["e_mu"]) / scaler["e_sd"], -10.0, 10.0).astype(np.float32)
    m_norm = np.clip((molt5 - scaler["m_mu"]) / scaler["m_sd"], -10.0, 10.0).astype(np.float32)
    s_norm = np.clip((smi_trfm - scaler["s_mu"]) / scaler["s_sd"], -10.0, 10.0).astype(np.float32)
    maccs_f = (maccs > 0.5).astype(np.float32)
    rxn_op = np.hstack([
        0.5 * pack.co_react_1024,
        0.5 * pack.rxn_diff_1024,
        pack.rxn_meta,
    ]).astype(np.float32)
    stereo_fg = np.hstack([
        0.5 * pack.chiral_sub_1024,
        maccs_f,
    ]).astype(np.float32)
    return p_norm, e_norm, m_norm, s_norm, rxn_op, stereo_fg


@torch.no_grad()
def predict_m7_net(
    model: RxnOperatorDualViewNet,
    arrays: tuple[np.ndarray, ...],
    indices: np.ndarray | None,
    device: str,
    batch_size: int = 512,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (pred_full, pred_rxnop, pred_sem, pred_sigma) in float64."""
    model.eval()
    cols = [a[indices] if indices is not None else a for a in arrays]
    n = len(cols[0])
    p_full = np.empty(n, dtype=np.float64)
    p_rxnop = np.empty(n, dtype=np.float64)
    p_sem = np.empty(n, dtype=np.float64)
    p_sig = np.empty(n, dtype=np.float64)
    for st in range(0, n, batch_size):
        ed = min(st + batch_size, n)
        bt = [torch.from_numpy(c[st:ed]).to(device) for c in cols]
        yf, yr, ys, _, _, lv = model(*bt)
        p_full[st:ed] = yf.cpu().numpy().astype(np.float64)
        p_rxnop[st:ed] = yr.cpu().numpy().astype(np.float64)
        p_sem[st:ed] = ys.cpu().numpy().astype(np.float64)
        p_sig[st:ed] = torch.exp(0.5 * lv).cpu().numpy().astype(np.float64)
    return p_full, p_rxnop, p_sem, p_sig


def train_one_m7_net(
    tr_arrays: tuple[np.ndarray, ...],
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
) -> tuple[RxnOperatorDualViewNet, dict[str, Any]]:
    set_deterministic_seed(seed)
    ds_fit = M7FeatureDataset(tr_arrays, fit_idx, y_all, sub_int, clust_int)
    sampler = GroupPairBatchSampler(sub_int[fit_idx], clust_int[fit_idx], batch_size=batch_size, seed=seed)
    loader_fit = DataLoader(ds_fit, batch_sampler=sampler, num_workers=0, pin_memory=device.startswith("cuda"))

    y_es_np = y_all[es_idx]
    model = RxnOperatorDualViewNet(
        rxn_op_dim=tr_arrays[4].shape[1],
        stereo_dim=tr_arrays[5].shape[1],
        esm_dim=tr_arrays[1].shape[1],
        molt5_dim=tr_arrays[2].shape[1],
        smitrfm_dim=tr_arrays[3].shape[1],
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=2.2e-2)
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
        for bp, be, bm, bs, bro, bsf, by, bsub, bcl in loader_fit:
            bp = bp.to(device)
            be = be.to(device)
            bm = bm.to(device)
            bs = bs.to(device)
            bro = bro.to(device)
            bsf = bsf.to(device)
            by = by.to(device)

            y_full, y_rxnop, y_sem, d_op, d_st, log_var = model(bp, be, bm, bs, bro, bsf)
            err_det = (by - y_full.detach())
            nll_unc = 0.5 * torch.mean(err_det * err_det * torch.exp(-log_var) + log_var)
            loss = (
                mse_fn(y_full, by)
                + 0.25 * mse_fn(y_rxnop, by)
                + 0.30 * mse_fn(y_sem, by)
                + 0.015 * torch.mean(d_op * d_op)
                + 0.025 * torch.mean(d_st * d_st)
                + 0.08 * nll_unc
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
                    loss = loss + pair_lambda * (
                        0.70 * huber_fn(y_full[pi] - y_full[pj], by[pi] - by[pj])
                        + 0.30 * huber_fn(y_rxnop[pi] - y_rxnop[pj], by[pi] - by[pj])
                    )

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        es_full, es_rxnop, es_sem, _ = predict_m7_net(model, tr_arrays, es_idx, device)
        rf = float(np.sqrt(np.mean(np.square(es_full - y_es_np))))
        rr = float(np.sqrt(np.mean(np.square(es_rxnop - y_es_np))))
        rs = float(np.sqrt(np.mean(np.square(es_sem - y_es_np))))
        es_score = 0.65 * rf + 0.15 * rr + 0.20 * rs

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
    sf, sr, ss, _ = predict_m7_net(model, tr_arrays, es_idx, device)
    soup_score = (
        0.65 * float(np.sqrt(np.mean(np.square(sf - y_es_np))))
        + 0.15 * float(np.sqrt(np.mean(np.square(sr - y_es_np))))
        + 0.20 * float(np.sqrt(np.mean(np.square(ss - y_es_np))))
    )
    if soup_score <= top_ckpts[0][0]:
        chosen_score, chosen_mode = soup_score, "top3_soup"
    else:
        model.load_state_dict(top_ckpts[0][2], strict=True)
        model.eval()
        chosen_score, chosen_mode = top_ckpts[0][0], "best_single"
    return model, {"best_es_score": chosen_score, "best_epoch": top_ckpts[0][1], "ckpt_mode": chosen_mode}


def run_2x5fold_m7(
    tr_x: np.ndarray,
    tr_esm_mean: np.ndarray,
    tr_esm_std: np.ndarray,
    tr_smi: np.ndarray,
    tr_pack: ChiralRxnPack,
    tr_y: np.ndarray,
    te_x: np.ndarray,
    te_esm_mean: np.ndarray,
    te_esm_std: np.ndarray,
    te_smi: np.ndarray,
    te_pack: ChiralRxnPack,
    iso_groups: list[str],
    sub_int: np.ndarray,
    clust_int: np.ndarray,
    seed: int,
    device: str,
) -> dict[str, np.ndarray]:
    """2x5-fold group-isolated cross-fitting outputting full, rxnop, semantic, and epistemic+aleatoric uncertainty."""
    n_tr = len(tr_y)
    n_reps = 2
    oof_full = np.full((n_reps, n_tr), np.nan, dtype=np.float64)
    oof_rxnop = np.full((n_reps, n_tr), np.nan, dtype=np.float64)
    oof_sem = np.full((n_reps, n_tr), np.nan, dtype=np.float64)
    oof_sig = np.full((n_reps, n_tr), np.nan, dtype=np.float64)

    te_full_l: list[np.ndarray] = []
    te_rxnop_l: list[np.ndarray] = []
    te_sem_l: list[np.ndarray] = []
    te_sig_l: list[np.ndarray] = []
    all_idx = np.arange(n_tr, dtype=np.int64)

    for rep in range(n_reps):
        folds = partition_groups(iso_groups, [0.20] * 5, seed=seed + 7100 + rep * 137)
        for fid, h_idx in enumerate(folds):
            h_mask = np.zeros(n_tr, dtype=bool)
            h_mask[h_idx] = True
            rem_idx = all_idx[~h_mask]
            rem_groups = [iso_groups[i] for i in rem_idx]
            fit_sub, es_sub = partition_groups(rem_groups, [0.90, 0.10], seed=seed + 7200 + rep * 50 + fid)
            fit_idx = rem_idx[fit_sub]
            es_idx = rem_idx[es_sub]

            sc, tr_arr = build_m7_arrays(tr_x, tr_esm_mean, tr_esm_std, tr_smi, tr_pack, fit_idx)
            te_arr = apply_m7_scaler(te_x, te_esm_mean, te_esm_std, te_smi, te_pack, sc)
            mdl, _ = train_one_m7_net(
                tr_arr, tr_y, sub_int, clust_int,
                fit_idx=fit_idx, es_idx=es_idx,
                seed=seed + 7300 + rep * 50 + fid,
                device=device,
            )
            of_f, of_r, of_s, of_u = predict_m7_net(mdl, tr_arr, h_idx, device)
            te_f, te_r, te_s, te_u = predict_m7_net(mdl, te_arr, None, device)
            oof_full[rep, h_idx] = of_f
            oof_rxnop[rep, h_idx] = of_r
            oof_sem[rep, h_idx] = of_s
            oof_sig[rep, h_idx] = of_u
            te_full_l.append(te_f)
            te_rxnop_l.append(te_r)
            te_sem_l.append(te_s)
            te_sig_l.append(te_u)

    assert np.isfinite(oof_full).all() and np.isfinite(oof_sem).all()
    oof_epi = np.abs(oof_full[0] - oof_full[1]) * 0.5
    te_full_stack = np.stack(te_full_l, axis=0)
    te_epi = np.std(te_full_stack, axis=0)
    return {
        "oof_full": np.mean(oof_full, axis=0),
        "oof_rxnop": np.mean(oof_rxnop, axis=0),
        "oof_sem": np.mean(oof_sem, axis=0),
        "oof_unc": np.sqrt(np.square(np.mean(oof_sig, axis=0)) + np.square(oof_epi)),
        "te_full": np.mean(te_full_stack, axis=0),
        "te_rxnop": np.mean(np.stack(te_rxnop_l, axis=0), axis=0),
        "te_sem": np.mean(np.stack(te_sem_l, axis=0), axis=0),
        "te_unc": np.sqrt(np.square(np.mean(np.stack(te_sig_l, axis=0), axis=0)) + np.square(te_epi)),
    }


# ==============================================================================
# Multi-Foundation 2D OOD Coordinates & Anisotropic Continuous Catalytic Memory
# ==============================================================================

def compute_m7_2d_dists_and_memory(
    tr_rows: list[dict[str, Any]],
    tr_x: np.ndarray,
    tr_esm_mean: np.ndarray,
    tr_smi: np.ndarray,
    tr_pack: ChiralRxnPack,
    tr_y: np.ndarray,
    oof_base: np.ndarray,
    te_rows: list[dict[str, Any]],
    te_x: np.ndarray,
    te_esm_mean: np.ndarray,
    te_smi: np.ndarray,
    te_pack: ChiralRxnPack,
    te_base: np.ndarray,
    folds5: list[np.ndarray],
    lmo_seed: int = 20261210,
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, dict[str, Any]]:
    """Compute multi-foundation 2D OOD coordinates + OOF-calibrated continuous 2D kernel residual memory."""
    n_tr = len(tr_rows)
    n_te = len(te_rows)
    all_seqs = [str(r["sequence"]).strip() for r in tr_rows] + [str(r["sequence"]).strip() for r in te_rows]
    all_subs = [tr_pack.sub_iso[i] for i in range(n_tr)] + [te_pack.sub_iso[i] for i in range(n_te)]
    p_codes, _ = pd.factorize(pd.Series(all_seqs), sort=True)
    m_codes, _ = pd.factorize(pd.Series(all_subs), sort=True)
    tr_p, te_p = p_codes[:n_tr], p_codes[n_tr:]
    tr_m, te_m = m_codes[:n_tr], m_codes[n_tr:]

    x_cat = np.vstack([tr_x, te_x])
    esm_cat = np.vstack([tr_esm_mean, te_esm_mean])
    smi_cat = np.vstack([tr_smi, te_smi])
    chiral_cat = np.vstack([tr_pack.chiral_sub_1024, te_pack.chiral_sub_1024])

    _, p_rep = np.unique(p_codes, return_index=True)
    _, m_rep = np.unique(m_codes, return_index=True)

    prot_u = l2_normalize(x_cat[p_rep, :1024].astype(np.float64)).astype(np.float32)
    esm_u = l2_normalize(esm_cat[p_rep].astype(np.float64)).astype(np.float32)

    mol_u = l2_normalize(x_cat[m_rep, 1024:1792].astype(np.float64)).astype(np.float32)
    smi_u = l2_normalize(smi_cat[m_rep].astype(np.float64)).astype(np.float32)
    fg_u = np.hstack([(chiral_cat[m_rep] > 0.0).astype(np.float32), (x_cat[m_rep, 1792:] > 0.5).astype(np.float32)])
    fg_pop = fg_u.sum(axis=1)

    def enz_dist_matrix(q_u: np.ndarray, b_u: np.ndarray) -> np.ndarray:
        s_p = prot_u[q_u] @ prot_u[b_u].T
        s_e = esm_u[q_u] @ esm_u[b_u].T
        return np.clip(1.0 - (0.55 * s_p + 0.45 * s_e).astype(np.float64), 0.0, 2.0)

    def chem_dist_matrices(q_u: np.ndarray, b_u: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        s_m = mol_u[q_u] @ mol_u[b_u].T
        s_s = smi_u[q_u] @ smi_u[b_u].T
        d_sem = 0.5 * np.clip(1.0 - (0.50 * s_m + 0.50 * s_s).astype(np.float64), 0.0, 2.0)
        inter = (fg_u[q_u] @ fg_u[b_u].T).astype(np.float64)
        union = fg_pop[q_u, None].astype(np.float64) + fg_pop[None, b_u].astype(np.float64) - inter
        d_tan = np.where(union > 0.0, np.clip(1.0 - inter / np.maximum(union, 1e-12), 0.0, 1.0), 1.0)
        return d_sem, d_tan, 0.50 * d_sem + 0.50 * d_tan

    def min_prot(q_c: np.ndarray, b_c: np.ndarray) -> np.ndarray:
        ub = np.unique(b_c)
        in_b = np.zeros(len(prot_u), dtype=bool)
        in_b[ub] = True
        uq, inv = np.unique(q_c, return_inverse=True)
        d_uq = np.zeros(len(uq), dtype=np.float64)
        miss = ~in_b[uq]
        if miss.any():
            d_uq[miss] = enz_dist_matrix(uq[miss], ub).min(axis=1)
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
            d_sem, d_tan, d_comb = chem_dist_matrices(uq[miss], ub)
            dm_uq[miss] = d_sem.min(axis=1)
            dt_uq[miss] = d_tan.min(axis=1)
            dc_uq[miss] = d_comb.min(axis=1)
        return dm_uq[inv], dt_uq[inv], dc_uq[inv]

    # 1. Exact OOF & Test 2D multi-foundation OOD coordinates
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

    mol_folds = partition_groups([f"mol::{int(x)}" for x in tr_m], [0.20] * 5, seed=lmo_seed)
    dt_lmo = np.empty(n_tr, dtype=np.float64)
    dc_lmo = np.empty(n_tr, dtype=np.float64)
    for h_idx in mol_folds:
        hm = np.zeros(n_tr, dtype=bool)
        hm[h_idx] = True
        _, dt_lmo[h_idx], dc_lmo[h_idx] = min_chem(tr_m[h_idx], tr_m[~hm])

    de_te = min_prot(te_p, tr_p)
    dm_te, dt_te, dc_te = min_chem(te_m, tr_m)

    # 2. Multi-scale kernel residual memory trained on cross-fitted residuals
    res_tr = (tr_y - oof_base).astype(np.float64)
    tr_rxn_u = tr_pack.rxn_unit_vec.astype(np.float32)
    te_rxn_u = te_pack.rxn_unit_vec.astype(np.float32)
    tr_vr = tr_pack.valid_rxn.astype(np.float32)
    te_vr = te_pack.valid_rxn.astype(np.float32)

    def eval_kernel_channels(
        q_p: np.ndarray,
        q_m: np.ndarray,
        q_rxn: np.ndarray,
        q_vr: np.ndarray,
        b_idx: np.ndarray,
    ) -> np.ndarray:
        b_p = tr_p[b_idx]
        b_m = tr_m[b_idx]
        b_res = res_tr[b_idx]
        b_rxn = tr_rxn_u[b_idx]
        b_vr = tr_vr[b_idx]

        uq_p, inv_qp = np.unique(q_p, return_inverse=True)
        ub_p, inv_bp = np.unique(b_p, return_inverse=True)
        de_u = enz_dist_matrix(uq_p, ub_p).astype(np.float32)

        uq_m, inv_qm = np.unique(q_m, return_inverse=True)
        ub_m, inv_bm = np.unique(b_m, return_inverse=True)
        _, dt_u, dc_u = chem_dist_matrices(uq_m, ub_m)
        dc_eff_u = (0.60 * dc_u + 0.40 * dt_u).astype(np.float32)

        # Enzyme-level multi-substrate shrunk residual anchor for homolog/same-enzyme shift
        enz_res_sum = np.bincount(inv_bp, weights=b_res, minlength=len(ub_p))
        enz_cnt = np.bincount(inv_bp, minlength=len(ub_p)).astype(np.float64)
        # Count distinct substrates per unique enzyme in bank
        df_eb = pd.DataFrame({"ep": inv_bp, "em": inv_bm})
        enz_nsub = df_eb.groupby("ep")["em"].nunique().reindex(range(len(ub_p)), fill_value=1).to_numpy(dtype=np.float64)
        enz_mean_res = (enz_res_sum / np.maximum(enz_cnt + 2.0, 1.0)) * ((enz_nsub - 0.5) / (enz_nsub + 1.5))
        ke_enz = np.exp(-de_u / 0.025).astype(np.float64)
        ch_enz_u = (ke_enz @ enz_mean_res) / (ke_enz.sum(axis=1) + 2.5)
        ch_enz = ch_enz_u[inv_qp]

        nq = len(q_p)
        out = np.zeros((nq, 3), dtype=np.float64)
        out[:, 2] = ch_enz
        blk = 1024
        for st in range(0, nq, blk):
            ed = min(st + blk, nq)
            de_blk = de_u[inv_qp[st:ed]][:, inv_bp]  # [B, Nb]
            dc_blk = dc_eff_u[inv_qm[st:ed]][:, inv_bm]  # [B, Nb]
            rxn_sim = np.clip(q_rxn[st:ed] @ b_rxn.T, -1.0, 1.0)
            both_vr = q_vr[st:ed, None] * b_vr[None, :]
            rxn_bonus = both_vr * (rxn_sim - 0.5)  # positive when reaction centers match, negative when opposite

            w1 = np.exp(np.clip(-de_blk / 0.025 - dc_blk / 0.075 + 0.70 * rxn_bonus, -35.0, 2.0)).astype(np.float64)
            w2 = np.exp(np.clip(-de_blk / 0.085 - dc_blk / 0.160 + 0.45 * rxn_bonus, -35.0, 2.0)).astype(np.float64)
            out[st:ed, 0] = (w1 @ b_res) / (w1.sum(axis=1) + 1.5)
            out[st:ed, 1] = (w2 @ b_res) / (w2.sum(axis=1) + 3.0)
        return out

    K_oof = np.zeros((n_tr, 3), dtype=np.float64)
    all_tr = np.arange(n_tr, dtype=np.int64)
    for k, h_idx in enumerate(folds5):
        hm = np.zeros(n_tr, dtype=bool)
        hm[h_idx] = True
        K_oof[h_idx] = eval_kernel_channels(
            tr_p[h_idx], tr_m[h_idx], tr_rxn_u[h_idx], tr_vr[h_idx], all_tr[~hm]
        )

    K_te = eval_kernel_channels(te_p, te_m, te_rxn_u, te_vr, all_tr)

    # Fit non-negative shrinkage weights via nested 5-fold CV on OOF residuals
    reg_mem = np.diag([25.0, 35.0, 45.0])

    def solve_alpha(mask: np.ndarray) -> np.ndarray:
        Km = K_oof[mask]
        rm = res_tr[mask]
        a = np.linalg.solve(Km.T @ Km + reg_mem, Km.T @ rm)
        a = np.clip(a, 0.0, 1.15)
        if a.sum() > 1.25:
            a = a * (1.25 / a.sum())
        return a

    nested_mem = np.zeros(n_tr, dtype=np.float64)
    for k in range(5):
        va = (fid == k)
        ak = solve_alpha(~va)
        nested_mem[va] = K_oof[va] @ ak

    mse_base = float(np.mean(res_tr ** 2))
    mse_mem = float(np.mean((res_tr - nested_mem) ** 2))
    alpha_final = solve_alpha(np.ones(n_tr, dtype=bool))
    if mse_mem > mse_base:
        alpha_final *= 0.25

    y_mem_oof = oof_base + K_oof @ alpha_final
    y_mem_te = te_base + K_te @ alpha_final
    mem_info = {
        "base_oof_rmse": math.sqrt(mse_base),
        "nested_mem_oof_rmse": math.sqrt(mse_mem),
        "alpha_channels": [round(float(v), 5) for v in alpha_final],
        "mean_abs_mem_shift_te": round(float(np.mean(np.abs(K_te @ alpha_final))), 5),
    }
    dists = {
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
    return dists, y_mem_oof, y_mem_te, mem_info


# ==============================================================================
# Uncertainty-Calibrated 2D Monotonic Continuous Gates (Tree-Free & Full)
# ==============================================================================

def _softmax_k(Z: np.ndarray) -> np.ndarray:
    Zm = Z - Z.max(axis=1, keepdims=True)
    E = np.exp(Zm)
    return E / E.sum(axis=1, keepdims=True)


def build_m7_gate_features(
    de: np.ndarray,
    dc: np.ndarray,
    dt: np.ndarray,
    unc: np.ndarray,
    F: np.ndarray,
) -> np.ndarray:
    pe_near = de / (de + 0.015)
    pe_far = de / (de + 0.080)
    pc = np.maximum(dc / (dc + 0.11), dt / (dt + 0.28))
    pu = unc / (unc + 1.00)
    dis = np.abs(F[:, 0] - F[:, 1])
    pd_sr = pc * (dis / (dis + 0.50))
    return np.column_stack([np.ones(len(de)), pe_near, pe_far, pc, pd_sr, pu])


def _unpack_m7_tri_logits(Xi: np.ndarray, p: np.ndarray) -> np.ndarray:
    u0, v0, uef, ven, vef, uc, udis, uunc, wen, wef, wc = p
    pen, pef, pci, pdi, pui = Xi[:, 1], Xi[:, 2], Xi[:, 3], Xi[:, 4], Xi[:, 5]
    z0 = u0 + uef * pef + uc * pci + udis * pdi + uunc * (pci * pui)
    z1 = v0 + ven * pen + vef * pef
    z2 = -wen * pen - wef * pef - wc * pci
    return np.column_stack([z0, z1, z2])


def fit_m7_tri2d_gate(
    tr_y: np.ndarray,
    F_oof: np.ndarray,
    F_te: np.ndarray,
    unc_oof: np.ndarray,
    unc_te: np.ndarray,
    dists: dict[str, np.ndarray],
    pathway_names: list[str],
    prior: np.ndarray | None = None,
    steps: int = 16,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Fit 3-pathway uncertainty + 2D monotonic OOD gate strictly on train OOF."""
    de_o = dists["de_oof"]
    dc_j = np.maximum(dists["dc_oof"], dists["dc_lmo"])
    dt_j = np.maximum(dists["dt_oof"], dists["dt_lmo"])
    fid = dists["fid"]

    X = build_m7_gate_features(de_o, dc_j, dt_j, unc_oof, F_oof)
    if prior is None:
        prior = np.array([-1.20, -0.35, 0.30, 0.55, 0.60, 1.35, 0.65, 0.45, 0.65, 0.50, 0.95], dtype=np.float64)
    reg_vec = np.array([0.008, 0.004, 0.05, 0.04, 0.04, 0.08, 0.08, 0.08, 0.04, 0.04, 0.08], dtype=np.float64)
    R_mat = np.diag(reg_vec + 1e-4)

    def solve_sub(idx: np.ndarray) -> np.ndarray:
        Xi, yi, Fi = X[idx], tr_y[idx], F_oof[idx]
        pen, pef, pci, pdi, pui = Xi[:, 1], Xi[:, 2], Xi[:, 3], Xi[:, 4], Xi[:, 5]
        p = prior.copy()
        n = float(len(yi))
        for _ in range(steps):
            W = _softmax_k(_unpack_m7_tri_logits(Xi, p))
            pred = (W * Fi).sum(axis=1)
            err = pred - yi
            gZ = W * (Fi - pred[:, None])
            J = np.column_stack([
                gZ[:, 0], gZ[:, 1], gZ[:, 0] * pef,
                gZ[:, 1] * pen, gZ[:, 1] * pef,
                gZ[:, 0] * pci, gZ[:, 0] * pdi, gZ[:, 0] * (pci * pui),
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
        nested_oof[va] = (_softmax_k(_unpack_m7_tri_logits(X[va], pk)) * F_oof[va]).sum(axis=1)

    oof_prior = (_softmax_k(_unpack_m7_tri_logits(X, prior)) * F_oof).sum(axis=1)
    mse_nested = float(np.mean((nested_oof - tr_y) ** 2))
    mse_prior = float(np.mean((oof_prior - tr_y) ** 2))
    p_final = solve_sub(np.ones(len(tr_y), dtype=bool))
    shrunk = False
    if mse_nested > mse_prior:
        p_final = 0.5 * p_final + 0.5 * prior
        shrunk = True

    W_oof = _softmax_k(_unpack_m7_tri_logits(X, p_final))
    pred_oof = (W_oof * F_oof).sum(axis=1)

    X_te = build_m7_gate_features(dists["de_te"], dists["dc_te"], dists["dt_te"], unc_te, F_te)
    W_te = _softmax_k(_unpack_m7_tri_logits(X_te, p_final))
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
