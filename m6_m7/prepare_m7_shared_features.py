"""Pool cached ESM-2 and SMILES-Transformer representations for M7."""

from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from experiment_data import DATA_ROOT, DEFAULT_OUT, SHARED, SPLITS

SMILES_ROOT = Path(os.environ.get("KCAT_SMILES", DATA_ROOT / "smiles"))
ESM_PROT_DIR = Path(os.environ.get("KCAT_ESM", DATA_ROOT / "esm"))
SEQ_SCENES = ("cluster40", "cluster60", "cluster80", "cluster90", "random")
STD_AA = set("ACDEFGHIKLMNPQRSTVWY")


def sanitize_20aa(seq: str) -> str:
    s = seq.strip().upper()
    if set(s) <= STD_AA:
        return s
    return "".join(c if c in STD_AA else "A" for c in s)


def seq_pdb_name(seq: str) -> str:
    return "seq_" + hashlib.sha256(seq.encode("utf-8")).hexdigest() + ".pdb"


def build_m7_shared_cache(out_root: Path, force: bool = False) -> Path:
    if not force and "KCAT_M7_NPZ" in os.environ:
        supplied = Path(os.environ["KCAT_M7_NPZ"])
        if not supplied.is_file():
            raise FileNotFoundError(supplied)
        return supplied
    t0 = time.time()
    cache_dir = out_root / "final_test_7scenes" / "m7_rxnop_mem" / "shared_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_npz = cache_dir / "m7_multi_foundation.npz"
    out_meta = cache_dir / "m7_multi_foundation_meta.json"

    if not force and out_npz.is_file() and out_meta.is_file():
        print(f"[SKIP] M7 shared multi-foundation cache already exists: {out_npz}", flush=True)
        return out_npz

    shared_dir = SHARED
    rows_meta = json.loads((shared_dir / "rows.json").read_text(encoding="utf-8"))
    n_total = len(rows_meta)
    uid_order = [str(r["row_uid"]) for r in rows_meta]
    uid_to_idx = {u: idx for idx, u in enumerate(uid_order)}
    print(f"[M7 PREP] Loaded rows.json with n_total={n_total} rows.", flush=True)

    # 1. Map every row_uid to canonical dataset (sequence, substrate)
    uid_to_seq: dict[str, str] = {}
    uid_to_sub: dict[str, str] = {}
    for sp in ("train", "valid", "test"):
        df_sp = pd.read_csv(
            SPLITS / "cluster40" / f"{sp}.csv",
            usecols=["row_uid", "sequence", "substrate"],
            keep_default_na=False,
        )
        for u, seq, sub in zip(df_sp["row_uid"].astype(str), df_sp["sequence"].astype(str), df_sp["substrate"].astype(str)):
            uid_to_seq[u] = seq.strip()
            uid_to_sub[u] = sub.strip()

    assert len(uid_to_seq) == n_total, f"Expected {n_total} row_uids, got {len(uid_to_seq)}"

    # 2. Average unsupervised SMILES-Transformer [1024] embeddings across all 5 sequence splits per substrate
    t_smi = time.time()
    sub_sum: dict[str, np.ndarray] = {}
    sub_cnt: dict[str, int] = {}
    for sc in SEQ_SCENES:
        for sp in ("train", "valid", "test"):
            csv_p = SPLITS / sc / f"{sp}.csv"
            npy_p = SMILES_ROOT / sc / f"{sp}_smiles.npy"
            df_sp = pd.read_csv(csv_p, usecols=["row_uid", "substrate"], keep_default_na=False)
            mat_sp = np.load(npy_p, allow_pickle=False, mmap_mode="r")
            assert len(df_sp) == mat_sp.shape[0] and mat_sp.shape[1] == 1024
            for sub_raw, vec in zip(df_sp["substrate"].astype(str), mat_sp):
                s_key = sub_raw.strip()
                v64 = np.asarray(vec, dtype=np.float64)
                if s_key not in sub_sum:
                    sub_sum[s_key] = v64.copy()
                    sub_cnt[s_key] = 1
                else:
                    sub_sum[s_key] += v64
                    sub_cnt[s_key] += 1

    smiles_trfm = np.empty((n_total, 1024), dtype=np.float32)
    for u, idx in uid_to_idx.items():
        s_key = uid_to_sub[u]
        smiles_trfm[idx] = (sub_sum[s_key] / float(sub_cnt[s_key])).astype(np.float32)
    assert np.isfinite(smiles_trfm).all(), "Non-finite values in smiles_trfm"
    print(
        f"[M7 PREP] Pooled 5-pass SMILES-Transformer for {len(sub_sum)} unique substrates "
        f"in {time.time() - t_smi:.1f}s.",
        flush=True,
    )

    # 3. Pool residue-level ESM-2 [L, 1280] -> (mean [1280], std [1280]) for all unique 20-AA sequences
    t_esm = time.time()
    clean_seqs = [sanitize_20aa(uid_to_seq[u]) for u in uid_order]
    uniq_clean = sorted(set(clean_seqs))
    seq_to_stats: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    for i_s, cseq in enumerate(uniq_clean, 1):
        pt_path = ESM_PROT_DIR / f"{seq_pdb_name(cseq)}.pt"
        if not pt_path.is_file():
            raise FileNotFoundError(f"Missing cached ESM-2 tensor: {pt_path}")
        tens = torch.load(pt_path, map_location="cpu", weights_only=True)
        arr = tens.detach().float()
        if arr.ndim != 2 or arr.shape[1] != 1280:
            raise RuntimeError(f"Unexpected ESM-2 shape {tuple(arr.shape)} in {pt_path}")
        mu = arr.mean(dim=0).numpy().astype(np.float16)
        sd = arr.std(dim=0, unbiased=False).numpy().astype(np.float16)
        seq_to_stats[cseq] = (mu, sd)
        if i_s % 2500 == 0 or i_s == len(uniq_clean):
            print(f"[M7 PREP] Pooled ESM-2 {i_s}/{len(uniq_clean)} unique sequences ({time.time() - t_esm:.1f}s)", flush=True)

    esm2_mean = np.empty((n_total, 1280), dtype=np.float16)
    esm2_std = np.empty((n_total, 1280), dtype=np.float16)
    for idx, cseq in enumerate(clean_seqs):
        mu, sd = seq_to_stats[cseq]
        esm2_mean[idx] = mu
        esm2_std[idx] = sd

    assert np.isfinite(esm2_mean.astype(np.float32)).all() and np.isfinite(esm2_std.astype(np.float32)).all()

    tmp_npz = cache_dir / f"m7_multi_foundation.{os.getpid()}.tmp.npz"
    np.savez(
        tmp_npz,
        esm2_mean=esm2_mean,
        esm2_std=esm2_std,
        smiles_trfm=smiles_trfm,
    )
    tmp_npz.replace(out_npz)

    meta = {
        "status": "complete",
        "n_rows": n_total,
        "n_unique_clean_sequences": len(uniq_clean),
        "n_unique_substrates": len(sub_sum),
        "esm2_dim": 1280,
        "smiles_trfm_dim": 1024,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    tmp_meta = cache_dir / f"m7_multi_foundation_meta.{os.getpid()}.tmp.json"
    tmp_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    tmp_meta.replace(out_meta)
    print(f"[M7 PREP DONE] Saved {out_npz} in {meta['elapsed_seconds']}s.", flush=True)
    return out_npz


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    build_m7_shared_cache(args.out_root.resolve(), force=args.force)


if __name__ == "__main__":
    main()
