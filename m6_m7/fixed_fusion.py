"""Fixed M6 F+T and M7 S+T readouts fitted from training OOF predictions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

# Same two-column simplex used in the archived stacking analysis.
PAIRS = {"M6_static_FT": ("F6", "T6"), "M7_static_ST": ("S10", "T7")}


def _vector(values):
    x = np.asarray(values, dtype=np.float64)
    if x.ndim == 2 and x.shape[1] == 1:
        x = x[:, 0]
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all():
        raise ValueError("Expected a nonempty finite vector")
    return x


def fit_pair(y_train, neural_oof, tree_oof):
    """Return (neural, tree) convex weights. No test labels or predictions enter this fit."""
    y, a, b = map(_vector, (y_train, neural_oof, tree_oof))
    if not (a.shape == b.shape == y.shape):
        raise ValueError("OOF vectors must have one entry per training label")
    d = a - b
    denom = d @ d
    # Identical OOF columns have no identifiable mixing weight. Use the first vertex.
    w = 1.0 if denom == 0 else float(np.clip((d @ (y - b)) / denom, 0, 1))
    return w, 1.0 - w


def predict_pair(weights, neural, tree):
    """Apply frozen weights in (neural, tree) order."""
    a, b = map(_vector, (neural, tree))
    w = _vector(weights)
    if a.shape != b.shape:
        raise ValueError("Prediction lengths differ")
    if w.shape != (2,) or np.any(w < 0) or not np.isclose(w.sum(), 1, rtol=0, atol=1e-10):
        raise ValueError("Expected two nonnegative weights summing to one")
    return np.column_stack((a, b)) @ w


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=PAIRS)
    parser.add_argument("inputs", type=Path, help="Aligned .npz arrays, see README")
    parser.add_argument("output", type=Path, help="New output directory")
    args = parser.parse_args()
    neural, tree = PAIRS[args.model]
    with np.load(args.inputs, allow_pickle=False) as data:
        w = fit_pair(data["y_train"], data[neural + "_oof"], data[tree + "_oof"])
        pred = predict_pair(w, data[neural], data[tree])
    args.output.mkdir(parents=True, exist_ok=False)
    np.save(args.output / (args.model + ".npy"), pred, allow_pickle=False)
    info = {"model": args.model, "weights": dict(zip((neural, tree), w))}
    (args.output / "weights.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
