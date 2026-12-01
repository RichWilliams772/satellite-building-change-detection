"""Baseline: absolute image differencing + a global threshold.

change_score(x) = mean over RGB of |after(x) - before(x)| / 255, in [0, 1].
The threshold that maximises change-class F1 on the *validation* split is
selected, then applied unchanged to the test split.

Usage:
    python scripts/baseline_diff.py --data data/levir256 --out results/baseline
"""
import argparse

import _path  # noqa: F401
import numpy as np
from tqdm import tqdm

from changedet.data import LevirCD
from changedet.metrics import compute_metrics
from changedet.utils import save_json

N_BINS = 256


def diff_score(a: np.ndarray, b: np.ndarray, smooth: float = 0.0) -> np.ndarray:
    import cv2
    d = np.abs(a.astype(np.float32) - b.astype(np.float32)).mean(axis=2) / 255.0
    if smooth > 0:
        d = cv2.GaussianBlur(d, (0, 0), smooth)
    return d


def histograms(ds, smooth):
    """Histogram of scores for change and no-change pixels (lets us evaluate
    every threshold in one pass)."""
    pos = np.zeros(N_BINS, np.int64)
    neg = np.zeros(N_BINS, np.int64)
    for i in tqdm(range(len(ds)), desc=f"{ds.split} scores", leave=False):
        a, b, m, _ = ds.load_raw(i)
        if ds.degradation is not None:
            from changedet.degrade import apply_degradation
            kind, level, target = ds.degradation
            b = apply_degradation(b, kind, level)
            if target == "both":
                a = apply_degradation(a, kind, level)
        s = diff_score(a, b, smooth)
        idx = np.clip((s * N_BINS).astype(int), 0, N_BINS - 1)
        pos += np.bincount(idx[m == 1], minlength=N_BINS)
        neg += np.bincount(idx[m == 0], minlength=N_BINS)
    return pos, neg


def metrics_at(pos, neg, t_bin):
    """Predict change for bins >= t_bin."""
    tp = int(pos[t_bin:].sum()); fn = int(pos[:t_bin].sum())
    fp = int(neg[t_bin:].sum()); tn = int(neg[:t_bin].sum())
    return compute_metrics(tp, fp, fn, tn)


def select_threshold(pos, neg):
    best = max(range(1, N_BINS), key=lambda t: metrics_at(pos, neg, t)["f1"])
    return best


def evaluate(data, split, threshold_bin, smooth, degradation=None):
    ds = LevirCD(data, split, degradation=degradation)
    pos, neg = histograms(ds, smooth)
    return metrics_at(pos, neg, threshold_bin)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/levir256")
    ap.add_argument("--out", default="results/baseline")
    ap.add_argument("--smooth", type=float, default=0.0,
                    help="optional Gaussian smoothing (sigma, px) of the difference map")
    args = ap.parse_args()

    val_pos, val_neg = histograms(LevirCD(args.data, "val"), args.smooth)
    t_bin = select_threshold(val_pos, val_neg)
    val = metrics_at(val_pos, val_neg, t_bin)
    test = evaluate(args.data, "test", t_bin, args.smooth)
    threshold = t_bin / N_BINS
    print(f"Selected threshold (val): {threshold:.4f}")
    print(f"val  F1={val['f1']:.4f} IoU={val['iou']:.4f}")
    print(f"test F1={test['f1']:.4f} IoU={test['iou']:.4f} P={test['precision']:.4f} R={test['recall']:.4f}")
    save_json({"threshold": threshold, "threshold_bin": t_bin, "n_bins": N_BINS,
               "smooth": args.smooth, "val": val, "test": test}, f"{args.out}/baseline.json")


if __name__ == "__main__":
    main()
