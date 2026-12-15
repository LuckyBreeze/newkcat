"""M7 seven-scenario runner with dynamic and fixed readouts."""

from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import ExtraTreesRegressor

from experiment_data import ALL_SCENARIOS, DEFAULT_OUT, SHARED, load_scenario_train_valid_test_7scenes
from model_utils import _atomic_to_csv, _save_npy_atomic, extract_chiral_rxn_pack
from fixed_fusion import fit_pair, predict_pair, PAIRS
from splits_and_metrics import eval_cluster_key_for_row, group_key_for_row, partition_groups, regression_metrics

from prepare_m7_shared_features import build_m7_shared_cache
from m7_rxnop_mem_net import (
    apply_m7_scaler,
    build_m7_arrays,
    compute_m7_2d_dists_and_memory,
    fit_m7_tri2d_gate,
    predict_m7_net,
    run_2x5fold_m7,
    train_one_m7_net,
)


def _load_m7_multi_foundation_slice(
    out_root: Path,
    tr_rows: list[dict[str, Any]],
    te_rows: list[dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    shared_npz = build_m7_shared_cache(out_root, force=False)
    rows_meta = json.loads((SHARED / "rows.json").read_text(encoding="utf-8"))
    uid_to_idx = {str(r["row_uid"]): idx for idx, r in enumerate(rows_meta)}
    tr_idx = np.array([uid_to_idx[str(r["row_uid"])] for r in tr_rows], dtype=np.int64)
    te_idx = np.array([uid_to_idx[str(r["row_uid"])] for r in te_rows], dtype=np.int64)
    with np.load(shared_npz, allow_pickle=False) as mf:
        esm_mu = mf["esm2_mean"]
        esm_sd = mf["esm2_std"]
        smi = mf["smiles_trfm"]
        if (esm_mu.shape != (len(rows_meta), 1280) or esm_sd.shape != esm_mu.shape
                or smi.shape != (len(rows_meta), 1024)):
            raise ValueError("M7 cache dimensions disagree with rows.json")
        tr_esm_mu = esm_mu[tr_idx].astype(np.float32)
        tr_esm_sd = esm_sd[tr_idx].astype(np.float32)
        tr_smi = smi[tr_idx].astype(np.float32)
        te_esm_mu = esm_mu[te_idx].astype(np.float32)
        te_esm_sd = esm_sd[te_idx].astype(np.float32)
        te_smi = smi[te_idx].astype(np.float32)
    return tr_esm_mu, tr_esm_sd, tr_smi, te_esm_mu, te_esm_sd, te_smi


def run_m7_test_case(
    scenario: str,
    seed: int,
    out_root: Path,
    device: str,
    force: bool = False,
) -> dict[str, Any]:
    t0 = time.time()
    case_dir = out_root / "final_test_7scenes" / "m7_rxnop_mem" / f"{scenario}_seed{seed}"
    cache_dir = case_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    if not force and (case_dir / "summary.json").is_file() and (case_dir / "test_predictions.csv").is_file() and "fixed_fusion" in json.loads((case_dir / "summary.json").read_text(encoding="utf-8")):
        print(f"[SKIP] M7 test {scenario} seed={seed} already done.", flush=True)
        return json.loads((case_dir / "summary.json").read_text(encoding="utf-8"))

    tr_rows, tr_x, tr_y, _, _, _, te_rows, te_x, te_y = load_scenario_train_valid_test_7scenes(scenario)
    te_ckeys = [eval_cluster_key_for_row(r, scenario) for r in te_rows]
    te_uids = [str(r["row_uid"]) for r in te_rows]

    tr_esm_mu, tr_esm_sd, tr_smi, te_esm_mu, te_esm_sd, te_smi = _load_m7_multi_foundation_slice(
        out_root, tr_rows, te_rows
    )
    print(
        f"[M7 {scenario} s{seed}] Loaded multi-foundation slices & extracting ChiralRxnPack "
        f"(n_train={len(tr_y)}, n_test={len(te_y)})...",
        flush=True,
    )
    mol_cache: dict[str, Any] = {}
    tr_pack = extract_chiral_rxn_pack(tr_rows, mol_cache)
    te_pack = extract_chiral_rxn_pack(te_rows, mol_cache)

    uniq_subs = {s: idx for idx, s in enumerate(sorted(set(tr_pack.sub_iso)))}
    sub_int = np.array([uniq_subs[s] for s in tr_pack.sub_iso], dtype=np.int64)
    eval_grps_tr = [eval_cluster_key_for_row(r, scenario) for r in tr_rows]
    uniq_cl = {c: idx for idx, c in enumerate(sorted(set(eval_grps_tr)))}
    clust_int = np.array([uniq_cl[c] for c in eval_grps_tr], dtype=np.int64)

    iso_groups = [group_key_for_row(r, scenario) for r in tr_rows]
    folds5 = partition_groups(iso_groups, [0.20] * 5, seed=seed + 5050)

    # 1. Single-model RxnOperatorDualViewNet check (90% train fit / 10% internal ES, 0% valid/test)
    p_sng_full = cache_dir / "M7_single_full_te.npy"
    p_sng_rxnop = cache_dir / "M7_single_rxnop_te.npy"
    p_sng_sem = cache_dir / "M7_single_sem_te.npy"
    if not force and all(p.is_file() for p in (p_sng_full, p_sng_rxnop, p_sng_sem)):
        m7_sng_full_te = np.load(p_sng_full)
        m7_sng_rxnop_te = np.load(p_sng_rxnop)
        m7_sng_sem_te = np.load(p_sng_sem)
    else:
        f_fit_idx, f_es_idx = partition_groups(iso_groups, [0.90, 0.10], seed=seed + 7020)
        sc_s, tr_s_arr = build_m7_arrays(tr_x, tr_esm_mu, tr_esm_sd, tr_smi, tr_pack, f_fit_idx)
        te_s_arr = apply_m7_scaler(te_x, te_esm_mu, te_esm_sd, te_smi, te_pack, sc_s)
        s_mdl, _ = train_one_m7_net(
            tr_s_arr, tr_y, sub_int, clust_int,
            fit_idx=f_fit_idx, es_idx=f_es_idx, seed=seed + 7000, device=device,
        )
        m7_sng_full_te, m7_sng_rxnop_te, m7_sng_sem_te, _ = predict_m7_net(s_mdl, te_s_arr, None, device)
        _save_npy_atomic(m7_sng_full_te, p_sng_full)
        _save_npy_atomic(m7_sng_rxnop_te, p_sng_rxnop)
        _save_npy_atomic(m7_sng_sem_te, p_sng_sem)

    # 2. 2x5-fold Cross-Fitted RxnOperatorDualViewNet
    m7_cache_files = {
        k: cache_dir / f"M7_{k}.npy"
        for k in ("oof_full", "oof_rxnop", "oof_sem", "oof_unc", "te_full", "te_rxnop", "te_sem", "te_unc")
    }
    t_nn = time.time()
    if not force and all(p.is_file() for p in m7_cache_files.values()):
        m7_out = {k: np.load(p) for k, p in m7_cache_files.items()}
        nn_tag = "cached"
    else:
        m7_out = run_2x5fold_m7(
            tr_x, tr_esm_mu, tr_esm_sd, tr_smi, tr_pack, tr_y,
            te_x, te_esm_mu, te_esm_sd, te_smi, te_pack,
            iso_groups, sub_int, clust_int, seed=seed, device=device,
        )
        for k, p in m7_cache_files.items():
            _save_npy_atomic(m7_out[k], p)
        nn_tag = f"{time.time() - t_nn:.1f}s"

    m7_sem_oof, m7_sem_te = m7_out["oof_sem"], m7_out["te_sem"]
    m7_rxnop_oof, m7_rxnop_te = m7_out["oof_rxnop"], m7_out["te_rxnop"]
    m7_full_oof, m7_full_te = m7_out["oof_full"], m7_out["te_full"]
    m7_unc_oof, m7_unc_te = m7_out["oof_unc"], m7_out["te_unc"]
    print(
        f"[M7 {scenario} s{seed}] RxnOperatorDualViewNet ({nn_tag}): "
        f"Sem_test={regression_metrics(te_y, m7_sem_te)['rmse']:.4f}, "
        f"RxnOp_test={regression_metrics(te_y, m7_rxnop_te)['rmse']:.4f}, "
        f"Full_test={regression_metrics(te_y, m7_full_te)['rmse']:.4f}",
        flush=True,
    )

    # 3. Anisotropic Multi-Scale 2D Continuous Catalytic Kernel Memory & Multi-Foundation 2D OOD Coords
    dists, m7_mem_oof, m7_mem_te, mem_info = compute_m7_2d_dists_and_memory(
        tr_rows, tr_x, tr_esm_mu, tr_smi, tr_pack, tr_y, m7_full_oof,
        te_rows, te_x, te_esm_mu, te_smi, te_pack, m7_full_te,
        folds5,
    )
    np.savez(cache_dir / "dists_m7_2d.npz", **dists)
    _save_npy_atomic(m7_mem_oof, cache_dir / "M7_mem_oof.npy")
    _save_npy_atomic(m7_mem_te, cache_dir / "M7_mem_te.npy")

    # 4. 100% Tree-Free Pure Neural + Continuous Kernel Memory 2D Router (M7_NeuralMem2D)
    F_nmem_oof = np.column_stack([m7_sem_oof, m7_rxnop_oof, m7_mem_oof])
    F_nmem_te = np.column_stack([m7_sem_te, m7_rxnop_te, m7_mem_te])
    prior_nmem = np.array([-1.05, -0.25, 0.30, 0.55, 0.60, 1.35, 0.65, 0.45, 0.70, 0.55, 1.05], dtype=np.float64)
    m7_nmem_oof, m7_nmem_te, W_nmem_te, nmem_gate_info = fit_m7_tri2d_gate(
        tr_y, F_nmem_oof, F_nmem_te, m7_unc_oof, m7_unc_te, dists,
        pathway_names=["M7_Sem_ens10", "M7_RxnOp_ens10", "M7_Mem_ens10"],
        prior=prior_nmem,
    )
    _save_npy_atomic(W_nmem_te, cache_dir / "M7_NeuralMem2D_weights_te.npy")

    # 5. Dual-Foundation ExtraTrees Specialist (ProtT5 + MolT5 + MACCS + ESM2_mean + SMILES_Trfm + ChiralRxn)
    p_et_oof = cache_dir / "ET_dual_oof.npy"
    p_et_te = cache_dir / "ET_dual_te.npy"
    t_et = time.time()
    if not force and p_et_oof.is_file() and p_et_te.is_file():
        et_dual_oof = np.load(p_et_oof)
        et_dual_te = np.load(p_et_te)
        et_tag = "cached"
    else:
        n_jobs = max(1, int(os.environ.get("OMP_NUM_THREADS", "7")))
        all_tr_idx = np.arange(len(tr_y), dtype=np.int64)
        tr_et_x = np.hstack([tr_x, tr_esm_mu, tr_smi, tr_pack.compact_et_extra]).astype(np.float32)
        te_et_x = np.hstack([te_x, te_esm_mu, te_smi, te_pack.compact_et_extra]).astype(np.float32)
        et_dual_oof = np.full(len(tr_y), np.nan, dtype=np.float64)
        for mf in range(5):
            h_idx = folds5[mf]
            hm = np.zeros(len(tr_y), dtype=bool)
            hm[h_idx] = True
            et_f = ExtraTreesRegressor(
                n_estimators=200, max_features=0.35, random_state=seed + 7500 + mf, n_jobs=n_jobs
            )
            et_f.fit(tr_et_x[all_tr_idx[~hm]], tr_y[all_tr_idx[~hm]])
            et_dual_oof[h_idx] = et_f.predict(tr_et_x[h_idx]).astype(np.float64)
        et_full = ExtraTreesRegressor(
            n_estimators=300, max_features=0.35, random_state=seed + 7000, n_jobs=n_jobs
        )
        et_full.fit(tr_et_x, tr_y)
        et_dual_te = et_full.predict(te_et_x).astype(np.float64)
        del tr_et_x, te_et_x
        _save_npy_atomic(et_dual_oof, p_et_oof)
        _save_npy_atomic(et_dual_te, p_et_te)
        et_tag = f"{time.time() - t_et:.1f}s"

    # 6. Full Uncertainty-Calibrated 2D Monotonic OOD Gates (with and without Kernel Memory)
    F_nomem_oof = np.column_stack([m7_sem_oof, m7_full_oof, et_dual_oof])
    F_nomem_te = np.column_stack([m7_sem_te, m7_full_te, et_dual_te])
    m7_nomem2d_oof, m7_nomem2d_te, _, nomem_gate_info = fit_m7_tri2d_gate(
        tr_y, F_nomem_oof, F_nomem_te, m7_unc_oof, m7_unc_te, dists,
        pathway_names=["M7_Sem_ens10", "M7_Full_ens10", "ET_DualFoundation"],
    )

    F_m7_oof = np.column_stack([m7_sem_oof, m7_mem_oof, et_dual_oof])
    F_m7_te = np.column_stack([m7_sem_te, m7_mem_te, et_dual_te])
    m7_rxnop2d_oof, m7_rxnop2d_te, W_m7_te, m7_gate_info = fit_m7_tri2d_gate(
        tr_y, F_m7_oof, F_m7_te, m7_unc_oof, m7_unc_te, dists,
        pathway_names=["M7_Sem_ens10", "M7_Mem_ens10", "ET_DualFoundation"],
    )
    _save_npy_atomic(W_m7_te, cache_dir / "M7_RxnOp2D_weights_te.npy")

    print(
        f"[M7 {scenario} s{seed}] ET_Dual ({et_tag})={regression_metrics(te_y, et_dual_te)['rmse']:.4f} | "
        f"M7_NeuralMem2D (0-tree)={regression_metrics(te_y, m7_nmem_te)['rmse']:.4f} | "
        f"M7_RxnOp2D={regression_metrics(te_y, m7_rxnop2d_te)['rmse']:.4f} "
        f"(mean_w={m7_gate_info['mean_test_weights']}, alpha_mem={mem_info['alpha_channels']})",
        flush=True,
    )

    # Fit the fixed readout on training OOF predictions only.
    fixed_name = "M7_static_ST"
    fixed_weights = fit_pair(tr_y, m7_sem_oof, et_dual_oof)
    fixed_te = predict_pair(fixed_weights, m7_sem_te, et_dual_te)
    all_eval_models = {fixed_name: fixed_te}
    all_eval_models["M7_Single_Sem"] = m7_sng_sem_te
    all_eval_models["M7_Single_RxnOp"] = m7_sng_rxnop_te
    all_eval_models["M7_Single_Full"] = m7_sng_full_te
    all_eval_models["M7_Sem_ens10"] = m7_sem_te
    all_eval_models["M7_RxnOp_ens10"] = m7_rxnop_te
    all_eval_models["M7_Full_ens10"] = m7_full_te
    all_eval_models["M7_Mem_ens10"] = m7_mem_te
    all_eval_models["M7_NeuralMem2D"] = m7_nmem_te
    all_eval_models["ET_DualFoundation"] = et_dual_te
    all_eval_models["M7_RxnOp_NoMem2D"] = m7_nomem2d_te
    all_eval_models["M7_RxnOp2D"] = m7_rxnop2d_te

    rows_out = []
    for mname, mpred in all_eval_models.items():
        metrics = regression_metrics(te_y, mpred)
        rho = pd.Series(te_y).rank().corr(pd.Series(mpred).rank())
        rows_out.append({
            "scenario": scenario, "seed": seed, "model": mname,
            "n_rows": metrics.pop("n"), "n_clusters": len(set(te_ckeys)),
            **metrics, "spearman": float(rho) if np.isfinite(rho) else None,
        })

    _atomic_to_csv(pd.DataFrame(rows_out), case_dir / "metrics_test.csv")
    pred_save = pd.DataFrame({
        "row_uid": te_uids,
        "cluster_key": te_ckeys,
        "y_true": te_y,
        "de_min": dists["de_te"],
        "dc_min": dists["dc_te"],
        "dtan_min": dists["dt_te"],
        "m7_unc": m7_unc_te,
        **all_eval_models,
    })
    _atomic_to_csv(pred_save, case_dir / "test_predictions.csv")

    summary = {
        "scenario": scenario,
        "seed": seed,
        "split": "official_test",
        "elapsed_seconds": round(time.time() - t0, 2),
        "catalytic_memory_info": mem_info,
        "neural_mem2d_gate_info": nmem_gate_info,
        "rxnop_nomem2d_gate_info": nomem_gate_info,
        "rxnop2d_gate_info": m7_gate_info,
        "fixed_fusion": {"model": fixed_name, "weights": dict(zip(PAIRS[fixed_name], fixed_weights))},
        "metrics": rows_out,
    }
    (case_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[M7 FINAL TEST DONE] {scenario} seed={seed} in {summary['elapsed_seconds']}s", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--scenario", required=True, choices=list(ALL_SCENARIOS))
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    n_thr = max(1, int(os.environ.get("OMP_NUM_THREADS", "7")))
    torch.set_num_threads(n_thr)

    out_root = args.out_root.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    run_m7_test_case(args.scenario, args.seed, out_root, args.device, force=args.force)


if __name__ == "__main__":
    main()
