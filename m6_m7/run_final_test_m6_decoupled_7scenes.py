"""M6 seven-scenario runner with dynamic and fixed readouts."""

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

from experiment_data import ALL_SCENARIOS, DEFAULT_OUT, load_scenario_train_valid_test_7scenes
from model_utils import _atomic_to_csv, _save_npy_atomic, extract_chiral_rxn_pack
from fixed_fusion import fit_pair, predict_pair, PAIRS
from splits_and_metrics import eval_cluster_key_for_row, group_key_for_row, partition_groups, regression_metrics

from m6_decoupled_net import (
    apply_decoupled_scaler,
    build_decoupled_arrays,
    compute_2d_ood_distances,
    fit_m6_neural_chem2d_gate,
    fit_m6_tri2d_gate,
    predict_decoupled_net,
    run_2x5fold_decoupled,
    train_one_decoupled_net,
)


def run_m6_test_case(
    scenario: str,
    seed: int,
    out_root: Path,
    device: str,
    force: bool = False,
) -> dict[str, Any]:
    t0 = time.time()
    case_dir = out_root / "final_test_7scenes" / "m6_decoupled" / f"{scenario}_seed{seed}"
    cache_dir = case_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    if not force and (case_dir / "summary.json").is_file() and (case_dir / "test_predictions.csv").is_file() and "fixed_fusion" in json.loads((case_dir / "summary.json").read_text(encoding="utf-8")):
        print(f"[SKIP] M6 decoupled test {scenario} seed={seed} already done.", flush=True)
        return json.loads((case_dir / "summary.json").read_text(encoding="utf-8"))

    tr_rows, tr_x, tr_y, _, _, _, te_rows, te_x, te_y = load_scenario_train_valid_test_7scenes(scenario)
    te_ckeys = [eval_cluster_key_for_row(r, scenario) for r in te_rows]
    te_uids = [str(r["row_uid"]) for r in te_rows]

    print(
        f"[M6 {scenario} s{seed}] Extracting Chiral & Reaction-Center features "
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

    # 1. Single-model DecoupledChiralRxnNet check (90% train fit / 10% internal ES, 0% valid/test)
    p_sng_full = cache_dir / "D3_single_full_te.npy"
    p_sng_sem = cache_dir / "D3_single_sem_te.npy"
    if not force and p_sng_full.is_file() and p_sng_sem.is_file():
        d3_single_full_te = np.load(p_sng_full)
        d3_single_sem_te = np.load(p_sng_sem)
    else:
        f_fit_idx, f_es_idx = partition_groups(iso_groups, [0.90, 0.10], seed=seed + 2020)
        sc_s, tr_s_arr = build_decoupled_arrays(tr_x, tr_pack, f_fit_idx)
        te_s_arr = apply_decoupled_scaler(te_x, te_pack, sc_s)
        s_mdl, _ = train_one_decoupled_net(
            tr_s_arr, tr_y, sub_int, clust_int,
            fit_idx=f_fit_idx, es_idx=f_es_idx, seed=seed + 2000, device=device,
        )
        d3_single_full_te, d3_single_sem_te = predict_decoupled_net(s_mdl, te_s_arr, None, device)
        _save_npy_atomic(d3_single_full_te, p_sng_full)
        _save_npy_atomic(d3_single_sem_te, p_sng_sem)

    # 2. 2x5-fold Cross-Fitted DecoupledChiralRxnNet (outputs BOTH semantic & chiral-rxn streams)
    p_oof_full = cache_dir / "D3_full_oof.npy"
    p_oof_sem = cache_dir / "D3_sem_oof.npy"
    p_te_full = cache_dir / "D3_full_te.npy"
    p_te_sem = cache_dir / "D3_sem_te.npy"
    t_d3 = time.time()
    if not force and all(p.is_file() for p in (p_oof_full, p_oof_sem, p_te_full, p_te_sem)):
        d3_full_oof = np.load(p_oof_full)
        d3_sem_oof = np.load(p_oof_sem)
        d3_full_te = np.load(p_te_full)
        d3_sem_te = np.load(p_te_sem)
        d3_tag = "cached"
    else:
        d3_full_oof, d3_sem_oof, d3_full_te, d3_sem_te = run_2x5fold_decoupled(
            tr_x, tr_pack, tr_y, te_x, te_pack,
            iso_groups, sub_int, clust_int, seed=seed, device=device,
        )
        _save_npy_atomic(d3_full_oof, p_oof_full)
        _save_npy_atomic(d3_sem_oof, p_oof_sem)
        _save_npy_atomic(d3_full_te, p_te_full)
        _save_npy_atomic(d3_sem_te, p_te_sem)
        d3_tag = f"{time.time()-t_d3:.1f}s"
    print(
        f"[M6 {scenario} s{seed}] DecoupledChiralRxnNet ({d3_tag}): "
        f"Sem_OOF={regression_metrics(tr_y, d3_sem_oof)['rmse']:.4f}, "
        f"Full_OOF={regression_metrics(tr_y, d3_full_oof)['rmse']:.4f}, "
        f"Sem_test={regression_metrics(te_y, d3_sem_te)['rmse']:.4f}, "
        f"Full_test={regression_metrics(te_y, d3_full_te)['rmse']:.4f}",
        flush=True,
    )

    # 3. Use the same tree fit as the original runner's uncached path.
    p_tree_oof = cache_dir / "ET_oof.npy"
    p_tree_te = cache_dir / "ET_te.npy"
    if not force and p_tree_oof.is_file() and p_tree_te.is_file():
        et_oof = np.load(p_tree_oof, allow_pickle=False)
        et_te = np.load(p_tree_te, allow_pickle=False)
    else:
        all_tr_idx = np.arange(len(tr_y), dtype=np.int64)
        tr_et_x = np.hstack([tr_x, tr_pack.compact_et_extra])
        te_et_x = np.hstack([te_x, te_pack.compact_et_extra])
        et_oof = np.full(len(tr_y), np.nan, dtype=np.float64)
        for mf in range(5):
            h_idx = folds5[mf]
            hm = np.zeros(len(tr_y), dtype=bool)
            hm[h_idx] = True
            et_f = ExtraTreesRegressor(n_estimators=200, max_features=0.5, random_state=seed + 500 + mf, n_jobs=7)
            et_f.fit(tr_et_x[all_tr_idx[~hm]], tr_y[all_tr_idx[~hm]])
            et_oof[h_idx] = et_f.predict(tr_et_x[h_idx]).astype(np.float64)
        et_full = ExtraTreesRegressor(n_estimators=300, max_features=0.5, random_state=seed, n_jobs=7)
        et_full.fit(tr_et_x, tr_y)
        et_te = et_full.predict(te_et_x).astype(np.float64)

        _save_npy_atomic(et_oof, p_tree_oof)
        _save_npy_atomic(et_te, p_tree_te)

    # 4. Compute exact 2D OOD distances & fit 2D monotonic continuous gates
    dists_path = cache_dir / "dists_2d.npz"
    if not force and dists_path.is_file():
        d_npz = np.load(dists_path, allow_pickle=False)
        dists = {k: d_npz[k] for k in d_npz.files}
    else:
        dists = compute_2d_ood_distances(tr_rows, tr_x, te_rows, te_x, folds5)
        np.savez(dists_path, **dists)

    m6_nn_oof, m6_nn_te, nn_gate_info = fit_m6_neural_chem2d_gate(
        tr_y, d3_sem_oof, d3_full_oof, d3_sem_te, d3_full_te, dists
    )
    F_d3_oof = np.column_stack([d3_sem_oof, d3_full_oof, et_oof])
    F_d3_te = np.column_stack([d3_sem_te, d3_full_te, et_te])
    m6_dec_oof, m6_dec_te, W_dec_te, dec_gate_info = fit_m6_tri2d_gate(
        tr_y, F_d3_oof, F_d3_te, dists,
        pathway_names=["D3_Semantic_ens10", "D3_Full_ens10", "ET_ChiralRxn_full"],
    )
    _save_npy_atomic(W_dec_te, cache_dir / "M6_Decoupled2D_weights_te.npy")

    print(
        f"[M6 {scenario} s{seed}] M6_Decoupled_Neural2D test_RMSE={regression_metrics(te_y, m6_nn_te)['rmse']:.4f} | "
        f"M6_Decoupled2D OOF_RMSE={regression_metrics(tr_y, m6_dec_oof)['rmse']:.4f}, "
        f"test_RMSE={regression_metrics(te_y, m6_dec_te)['rmse']:.4f} "
        f"(mean_w={dec_gate_info['mean_test_weights']})",
        flush=True,
    )

    # Fit the fixed readout on training OOF predictions only.
    fixed_name = "M6_static_FT"
    fixed_weights = fit_pair(tr_y, d3_full_oof, et_oof)
    fixed_te = predict_pair(fixed_weights, d3_full_te, et_te)
    all_eval_models = {fixed_name: fixed_te}
    all_eval_models["ET_ChiralRxn_full"] = et_te
    all_eval_models["D3_Decoupled_Single"] = d3_single_full_te
    all_eval_models["D3_Semantic_Single"] = d3_single_sem_te
    all_eval_models["D3_Semantic_ens10"] = d3_sem_te
    all_eval_models["D3_Full_ens10"] = d3_full_te
    all_eval_models["M6_Decoupled_Neural2D"] = m6_nn_te
    all_eval_models["M6_Decoupled2D"] = m6_dec_te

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
        **all_eval_models,
    })
    _atomic_to_csv(pred_save, case_dir / "test_predictions.csv")

    summary = {
        "scenario": scenario,
        "seed": seed,
        "split": "official_test",
        "elapsed_seconds": round(time.time() - t0, 2),
        "neural_chem2d_gate_info": nn_gate_info,
        "decoupled_tri2d_gate_info": dec_gate_info,
        "fixed_fusion": {"model": fixed_name, "weights": dict(zip(PAIRS[fixed_name], fixed_weights))},
        "metrics": rows_out,
    }
    (case_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[M6 FINAL TEST DONE] {scenario} seed={seed} in {summary['elapsed_seconds']}s", flush=True)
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
    run_m6_test_case(args.scenario, args.seed, out_root, args.device, force=args.force)


if __name__ == "__main__":
    main()
