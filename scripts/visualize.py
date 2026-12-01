"""Qualitative comparison figure: before | after | reference | diff | U-Net | U-Net+aug.

Predictions are coloured by error type: white = correct change (TP),
red = false alarm (FP), green = missed change (FN), black = correct no-change.

Usage:
    python scripts/visualize.py --data data/levir256 --n 6
    python scripts/visualize.py --data data/levir256 --names test_7_1_2.png test_20_3_0.png
    python scripts/visualize.py --data data/levir256 --degrade blur 2.0   # same, on degraded inputs
"""
import argparse
from pathlib import Path

import _path  # noqa: F401
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from baseline_diff import diff_score
from changedet.data import LevirCD, to_tensor
from changedet.degrade import apply_degradation
from changedet.utils import get_device, load_json
from evaluate import load_unet


def error_map(pred, gt):
    out = np.zeros(gt.shape + (3,), np.uint8)
    out[pred & gt] = (255, 255, 255)
    out[pred & ~gt] = (230, 50, 50)
    out[~pred & gt] = (40, 200, 80)
    return out


def pick_examples(ds, n, seed=0):
    """Pick n test patches with a meaningful amount of change, spread over the split."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(ds))
    picked = []
    for i in order:
        m = ds.load_raw(i)[2]
        if 0.03 < m.mean() < 0.5:
            picked.append(i)
        if len(picked) == n:
            break
    return picked


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/levir256")
    ap.add_argument("--baseline", default="results/baseline/baseline.json")
    ap.add_argument("--unet", default="checkpoints/unet/best.pt")
    ap.add_argument("--unet-aug", default="checkpoints/unet_aug/best.pt")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--names", nargs="*", help="specific test patch file names")
    ap.add_argument("--degrade", nargs=2, metavar=("KIND", "LEVEL"),
                    help="degrade the after image, e.g. --degrade jpeg 10")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="paper/figures/qualitative.png")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = get_device(args.device)
    ds = LevirCD(args.data, "test")
    base = load_json(args.baseline)
    models = {k: load_unet(p, device) for k, p in (("U-Net", args.unet), ("U-Net + aug", args.unet_aug))
              if Path(p).exists()}

    idxs = [ds.names.index(n) for n in args.names] if args.names else pick_examples(ds, args.n, args.seed)
    cols = ["Before", "After", "Reference", "Image diff"] + list(models)
    fig, axes = plt.subplots(len(idxs), len(cols), figsize=(2.1 * len(cols), 2.1 * len(idxs)),
                             squeeze=False)
    for r, i in enumerate(idxs):
        a, b, m, name = ds.load_raw(i)
        if args.degrade:
            b = apply_degradation(b, args.degrade[0], args.degrade[1])
        gt = m.astype(bool)
        panels = [a, b, np.stack([gt * 255] * 3, -1).astype(np.uint8),
                  error_map(diff_score(a, b, base["smooth"]) >= base["threshold"], gt)]
        x = torch.cat([to_tensor(a), to_tensor(b)], 0)[None].to(device)
        with torch.no_grad():
            for model in models.values():
                pred = (torch.sigmoid(model(x))[0, 0].cpu().numpy() >= 0.5)
                panels.append(error_map(pred, gt))
        for c, img in enumerate(panels):
            ax = axes[r, c]
            ax.imshow(img)
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(cols[c], fontsize=9)
        axes[r, 0].set_ylabel(Path(name).stem, fontsize=7)
    title = "White = correct change, red = false alarm, green = missed change"
    if args.degrade:
        title += f"  |  after image degraded: {args.degrade[0]}={args.degrade[1]}"
    fig.suptitle(title, fontsize=8, y=0.995)
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=200, bbox_inches="tight")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
