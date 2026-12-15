"""Shared M6/M7 preprocessing, sampling and I/O from the original training jobs."""
from __future__ import annotations
from collections import Counter, defaultdict
import math
import os
from pathlib import Path
import random
from typing import Any

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem
import torch
from torch.utils.data import Sampler

PROT_DIM = 1024
MOLT5_DIM = 768
MACCS_DIM = 167
TOTAL_FEAT_DIM = PROT_DIM + MOLT5_DIM + MACCS_DIM


def split_catapro_features(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if matrix.ndim != 2 or matrix.shape[1] != TOTAL_FEAT_DIM:
        raise ValueError(f"Expected [N, {TOTAL_FEAT_DIM}] feature matrix, got {matrix.shape}")
    if not np.isfinite(matrix).all():
        raise ValueError("Nonfinite entries in feature matrix")
    prot = matrix[:, :PROT_DIM].astype(np.float32, copy=False)
    molt5 = matrix[:, PROT_DIM : PROT_DIM + MOLT5_DIM].astype(np.float32, copy=False)
    maccs = matrix[:, PROT_DIM + MOLT5_DIM :].astype(np.float32, copy=False)
    return prot, molt5, maccs


def l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, eps)


def set_deterministic_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def _atomic_to_csv(df: pd.DataFrame, path: Path) -> None:
    import socket
    tmp = path.with_name(f".{path.name}.{socket.gethostname()}.{os.getpid()}.tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


class ChiralRxnPack:
    def __init__(
        self,
        sub_iso: list[str],
        valid_rxn: np.ndarray,
        diff_sig: list[str],
        chiral_sub_1024: np.ndarray,
        co_react_1024: np.ndarray,
        rxn_diff_1024: np.ndarray,
        rxn_meta: np.ndarray,
        rxn_unit_vec: np.ndarray,
        compact_et_extra: np.ndarray,
    ):
        self.sub_iso = sub_iso
        self.valid_rxn = valid_rxn          # [N] float32 in {0, 1}
        self.diff_sig = diff_sig            # [N] canonical reaction sig or ""
        self.chiral_sub_1024 = chiral_sub_1024  # [N, 1024] float32 log1p chiral Morgan
        self.co_react_1024 = co_react_1024      # [N, 1024] float32 log1p co-reactant Morgan
        self.rxn_diff_1024 = rxn_diff_1024      # [N, 1024] float32 signed log1p diff Morgan
        self.rxn_meta = rxn_meta                # [N, 6] float32 stoichiometric descriptors
        self.rxn_unit_vec = rxn_unit_vec        # [N, 1024] float32 L2-normalized diff vec
        self.compact_et_extra = compact_et_extra


def extract_chiral_rxn_pack(rows: list[dict[str, Any]], mol_cache: dict[str, Any]) -> ChiralRxnPack:
    def parse_frag(smi: str):
        s = smi.strip()
        if s not in mol_cache:
            if not s or s == "nan":
                mol_cache[s] = None
            else:
                m = Chem.MolFromSmiles(s)
                if m is None:
                    mol_cache[s] = None
                else:
                    c_iso = Chem.MolToSmiles(m, isomericSmiles=True, canonical=True)
                    cnt = AllChem.GetHashedMorganFingerprint(m, 2, nBits=1024, useChirality=True)
                    vec = np.zeros(1024, dtype=np.float32)
                    for k, v in cnt.GetNonzeroElements().items():
                        vec[k] = float(v)
                    mol_cache[s] = (c_iso, vec, int(m.GetNumHeavyAtoms()))
        return mol_cache[s]

    n = len(rows)
    sub_iso_list: list[str] = []
    diff_sig_list: list[str] = []
    valid_rxn = np.zeros(n, dtype=np.float32)
    chiral_sub = np.zeros((n, 1024), dtype=np.float32)
    co_react = np.zeros((n, 1024), dtype=np.float32)
    rxn_diff = np.zeros((n, 1024), dtype=np.float32)
    rxn_meta = np.zeros((n, 6), dtype=np.float32)

    for i, r in enumerate(rows):
        sr = str(r["substrate"]).strip()
        rr = str(r.get("reaction_smiles", "")).strip()
        sp = [parse_frag(p) for p in sr.split(".") if p.strip()]
        if not sp or any(x is None for x in sp):
            sub_iso_list.append(f"RAW::{sr}")
            diff_sig_list.append("")
            continue

        c_iso = ".".join(sorted(x[0] for x in sp))
        sub_iso_list.append(c_iso)
        sub_raw_cnt = np.sum([x[1] for x in sp], axis=0)
        heavy_sub = sum(x[2] for x in sp)
        chiral_sub[i] = np.log1p(sub_raw_cnt)
        rxn_meta[i, 3] = math.log1p(heavy_sub)

        if ">>" not in rr:
            diff_sig_list.append("")
            continue
        ls, rs = rr.split(">>", 1)
        lp = [parse_frag(p) for p in ls.split(".") if p.strip()]
        rp = [parse_frag(p) for p in rs.split(".") if p.strip()]
        if not lp or not rp or any(x is None for x in lp) or any(x is None for x in rp):
            diff_sig_list.append("")
            continue

        lc = Counter(x[0] for x in lp)
        rc = Counter(x[0] for x in rp)
        nl = list((lc - rc).elements())
        nr = list((rc - lc).elements())
        if all(x[0] in lc for x in sp) and nl and nr:
            valid_rxn[i] = 1.0
            ol = [x for x in nl if x not in {"[H+]", "[OH-]"}]
            or_ = [x for x in nr if x not in {"[H+]", "[OH-]"}]
            diff_sig_list.append(".".join(sorted(ol)) + ">>" + ".".join(sorted(or_)))

            lhs_cnt = np.sum([x[1] for x in lp], axis=0)
            rhs_cnt = np.sum([x[1] for x in rp], axis=0)
            co_cnt = np.maximum(lhs_cnt - sub_raw_cnt, 0.0)
            co_react[i] = np.log1p(co_cnt)
            d_cnt = rhs_cnt - lhs_cnt
            rxn_diff[i] = np.sign(d_cnt) * np.log1p(np.abs(d_cnt))

            heavy_lhs = sum(x[2] for x in lp)
            heavy_rhs = sum(x[2] for x in rp)
            heavy_co = max(heavy_lhs - heavy_sub, 0)
            rxn_meta[i, 0] = 1.0
            rxn_meta[i, 1] = math.log1p(len(lp))
            rxn_meta[i, 2] = math.log1p(len(rp))
            rxn_meta[i, 4] = math.log1p(heavy_co)
            rxn_meta[i, 5] = float(heavy_rhs - heavy_lhs) / 20.0
        else:
            diff_sig_list.append("")

    norms = np.linalg.norm(rxn_diff, axis=1, keepdims=True)
    rxn_unit = np.where(norms > 1e-8, rxn_diff / np.maximum(norms, 1e-8), 0.0).astype(np.float32)

    # Fold 1024 -> 256 for tree efficiency without losing chiral/reaction signal
    sub_256 = chiral_sub.reshape(n, 4, 256).sum(axis=1)
    co_256 = co_react.reshape(n, 4, 256).sum(axis=1)
    diff_256 = rxn_diff.reshape(n, 4, 256).sum(axis=1)
    compact_et = np.hstack([sub_256, co_256, diff_256, rxn_meta]).astype(np.float32)

    return ChiralRxnPack(
        sub_iso=sub_iso_list,
        valid_rxn=valid_rxn,
        diff_sig=diff_sig_list,
        chiral_sub_1024=chiral_sub,
        co_react_1024=co_react,
        rxn_diff_1024=rxn_diff,
        rxn_meta=rxn_meta,
        rxn_unit_vec=rxn_unit,
        compact_et_extra=compact_et,
    )


class GroupPairBatchSampler(Sampler[list[int]]):
    """Visits every training example once per epoch while co-locating substrate/cluster pairs."""

    def __init__(self, sub_ids: np.ndarray, clust_ids: np.ndarray, batch_size: int = 128, seed: int = 1024):
        self.n = len(sub_ids)
        self.batch_size = batch_size
        self.seed = seed
        self.epoch = 0

        sub_buckets: dict[int, list[int]] = defaultdict(list)
        clust_buckets: dict[int, list[int]] = defaultdict(list)
        for idx, (s, c) in enumerate(zip(sub_ids.tolist(), clust_ids.tolist())):
            sub_buckets[s].append(idx)
            clust_buckets[c].append(idx)
        self.multi_sub = [v for v in sub_buckets.values() if len(v) >= 2]
        self.multi_clust = [v for v in clust_buckets.values() if len(v) >= 2]

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch * 997)
        self.epoch += 1
        used = np.zeros(self.n, dtype=bool)
        ordered: list[int] = []

        # Interleave shuffled substrate pairs and cluster pairs first so batches are rich in valid pairs
        cand_groups = list(self.multi_sub) + list(self.multi_clust)
        rng.shuffle(cand_groups)
        for grp in cand_groups:
            avail = [i for i in grp if not used[i]]
            if len(avail) >= 2:
                rng.shuffle(avail)
                # Take in pairs so pairs land in the same batch
                take_even = (len(avail) // 2) * 2
                for i in avail[:take_even]:
                    used[i] = True
                    ordered.append(i)

        rem = np.where(~used)[0].tolist()
        rng.shuffle(rem)
        ordered.extend(rem)

        batches = [ordered[i : i + self.batch_size] for i in range(0, self.n, self.batch_size)]
        rng.shuffle(batches)
        return iter(batches)

    def __len__(self) -> int:
        return (self.n + self.batch_size - 1) // self.batch_size


def _save_npy_atomic(arr: np.ndarray, path: Path) -> None:
    tmp = path.with_name(f"{path.stem}.tmp.{os.getpid()}.npy")
    np.save(tmp, arr)
    tmp.replace(path)
