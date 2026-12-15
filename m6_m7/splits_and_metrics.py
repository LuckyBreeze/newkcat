"""Scenario-specific isolation groups, grouped splits and regression metrics."""
from __future__ import annotations

import hashlib
from typing import Any

import numpy as np


def group_key_for_row(row: dict[str, Any], scenario: str) -> str:
    """Return isolation group key matching the scenario's deployment boundary.

    - For cluster* scenarios: isolate strictly by cluster_id (falling back to sequence_id).
    - For random scenario: isolate exact (sequence, substrate) pairs so duplicate/replicate
      assays never leak across R/G or OOF folds, while preserving cross-substrate queries
      for known enzymes (matching random split's evaluation regime).
    """
    if scenario != "random":
        cid = str(row.get("cluster_id", "")).strip()
        if not cid:
            raise ValueError(f"Missing cluster_id in non-random scenario {scenario}")
        return f"cluster::{cid}"
    seq = str(row["sequence"]).strip()
    sub = str(row["substrate"]).strip()
    digest = hashlib.sha256(f"{seq}||{sub}".encode("utf-8")).hexdigest()
    return f"pair::{digest}"


def eval_cluster_key_for_row(row: dict[str, Any], scenario: str) -> str:
    """Unit of resampling for paired bootstrap & valid_tune/valid_cal isolation.

    Always groups at least at the enzyme (sequence_id) or cluster_id level so
    multiple substrates on the same enzyme are NEVER treated as independent samples.
    """
    if scenario != "random":
        cid = str(row.get("cluster_id", "")).strip()
        if cid:
            return f"cluster::{cid}"
    sid = str(row.get("sequence_id", "")).strip()
    if sid:
        return f"seq::{sid}"
    return f"seqhash::{hashlib.sha256(str(row['sequence']).strip().encode('utf-8')).hexdigest()}"


def partition_groups(
    group_keys: list[str], fractions: list[float], seed: int
) -> list[np.ndarray]:
    """Deterministically assign whole groups to buckets matching target row fractions."""
    if abs(sum(fractions) - 1.0) > 1e-6:
        raise ValueError("Fractions must sum to 1.0")
    unique_groups: dict[str, list[int]] = {}
    for idx, g in enumerate(group_keys):
        unique_groups.setdefault(g, []).append(idx)

    # Sort unique group names first for hash-seed independence, then shuffle with rng
    sorted_names = sorted(unique_groups.keys())
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(sorted_names))
    shuffled_names = [sorted_names[i] for i in perm]

    n_total = len(group_keys)
    targets = [f * n_total for f in fractions]
    buckets: list[list[int]] = [[] for _ in fractions]
    counts = [0 for _ in fractions]

    for gname in shuffled_names:
        members = unique_groups[gname]
        # Assign to bucket with largest remaining deficit (ensuring every bucket gets >=1 group)
        deficits = [targets[b] - counts[b] for b in range(len(fractions))]
        best_b = int(np.argmax(deficits))
        buckets[best_b].extend(members)
        counts[best_b] += len(members)

    out = [np.asarray(sorted(b), dtype=np.int64) for b in buckets]
    # Verify disjointness and completeness
    all_idx = np.concatenate(out)
    if len(all_idx) != n_total or len(np.unique(all_idx)) != n_total:
        raise RuntimeError("Group partition failed completeness/disjointness")
    bucket_sets = [{group_keys[i] for i in arr} for arr in out]
    for i in range(len(bucket_sets)):
        for j in range(i + 1, len(bucket_sets)):
            if bucket_sets[i] & bucket_sets[j]:
                raise RuntimeError("Group leakage across buckets")
    return out


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float | None]:
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(y_pred, dtype=np.float64)
    if len(y) == 0:
        return {"n": 0, "rmse": None, "mae": None, "r2": None, "pcc": None}
    err = p - y
    mse = float(np.mean(err * err))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(err)))
    sst = float(np.sum(np.square(y - np.mean(y))))
    r2 = float(1.0 - np.sum(err * err) / sst) if sst > 1e-12 and len(y) > 1 else None
    pcc = None
    if len(y) > 1 and np.std(y) > 1e-12 and np.std(p) > 1e-12:
        pcc = float(np.corrcoef(y, p)[0, 1])
    return {"n": int(len(y)), "rmse": rmse, "mae": mae, "r2": r2, "pcc": pcc}


def cluster_paired_bootstrap_delta_rmse(
    y_true: np.ndarray,
    pred_candidate: np.ndarray,
    pred_baseline: np.ndarray,
    cluster_keys: list[str],
    n_boot: int = 2000,
    seed: int = 2026,
    non_inferiority_tol: float = 0.005,
) -> dict[str, Any]:
    """Compute ΔRMSE = RMSE(candidate) - RMSE(baseline) with cluster-level paired bootstrap.

    Negative ΔRMSE means candidate improves over baseline.
    One-sided 95% upper bound UB95 <= non_inferiority_tol tests non-inferiority.
    """
    y = np.asarray(y_true, dtype=np.float64)
    pc = np.asarray(pred_candidate, dtype=np.float64)
    pb = np.asarray(pred_baseline, dtype=np.float64)
    n = len(y)
    if n == 0:
        return {
            "n_rows": 0,
            "n_clusters": 0,
            "rmse_candidate": None,
            "rmse_baseline": None,
            "delta_rmse": None,
            "ci95_two_sided": [None, None],
            "ub95_one_sided": None,
            "non_inferior_at_tol": None,
        }

    sq_c = np.square(pc - y)
    sq_b = np.square(pb - y)
    rmse_c = float(np.sqrt(np.mean(sq_c)))
    rmse_b = float(np.sqrt(np.mean(sq_b)))
    delta = rmse_c - rmse_b

    groups: dict[str, list[int]] = {}
    for i, k in enumerate(cluster_keys):
        groups.setdefault(k, []).append(i)
    group_names = sorted(groups.keys())
    g_count = len(group_names)

    if g_count < 2:
        return {
            "n_rows": int(n),
            "n_clusters": int(g_count),
            "rmse_candidate": rmse_c,
            "rmse_baseline": rmse_b,
            "delta_rmse": delta,
            "ci95_two_sided": [None, None],
            "ub95_one_sided": None,
            "non_inferior_at_tol": None,
        }

    # Pre-aggregate sum of squared errors and counts per cluster for fast exact bootstrap!
    g_sq_c = np.array([np.sum(sq_c[groups[g]]) for g in group_names], dtype=np.float64)
    g_sq_b = np.array([np.sum(sq_b[groups[g]]) for g in group_names], dtype=np.float64)
    g_n = np.array([len(groups[g]) for g in group_names], dtype=np.float64)

    rng = np.random.default_rng(seed)
    boot_idx = rng.integers(0, g_count, size=(n_boot, g_count))
    tot_n = np.sum(g_n[boot_idx], axis=1)
    boot_rmse_c = np.sqrt(np.sum(g_sq_c[boot_idx], axis=1) / tot_n)
    boot_rmse_b = np.sqrt(np.sum(g_sq_b[boot_idx], axis=1) / tot_n)
    boot_deltas = boot_rmse_c - boot_rmse_b

    ci_low, ci_high = np.quantile(boot_deltas, [0.025, 0.975])
    ub95 = float(np.quantile(boot_deltas, 0.95))
    return {
        "n_rows": int(n),
        "n_clusters": int(g_count),
        "rmse_candidate": rmse_c,
        "rmse_baseline": rmse_b,
        "delta_rmse": delta,
        "ci95_two_sided": [float(ci_low), float(ci_high)],
        "ub95_one_sided": ub95,
        "non_inferior_at_tol": bool(ub95 <= non_inferiority_tol),
    }
