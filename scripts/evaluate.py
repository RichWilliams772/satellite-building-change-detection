"""Evaluate all three methods on the clean test split and on degraded copies.

Methods:
    diff      thresholded absolute difference (threshold from results/baseline/baseline.json)
    unet      U-Net trained without quality augmentation
    unet_aug  U-Net trained with brightness / blur / JPEG augmentation

Degradations (changedet/degrade.py TEST_DEGRADATIONS) are applied to copies of
the test images in memory; labels are unchanged. By default only the "after"
image is degraded, simulating two acquisitions of different quality.

Writes results/metrics.csv (one row per method x condition).

Usage:
    python scripts/evaluate.py --data data/levir256
"""
import argparse
import csv
from pathlib import Path

import _path  # noqa: F401
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

import baseline_diff
from changedet.data import LevirCD
from changedet.degrade import TEST_DEGRADATIONS
from changedet.metrics import ConfusionMeter
from changedet.unet import UNet
from changedet.utils import get_device, load_json

FIELDS = ["method", "condition", "kind", "level", "precision", "recall", "f1", "iou", "oa"]


def load_unet(ckpt_path, device):
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = UNet(in_channels=6, out_channels=1, base=state["args"].get("base", 32)).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    return model


@torch.no_grad()
def eval_unet(model, data, degradation, device, batch_size, workers):
    ds = LevirCD(data, "test", degradation=degradation)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=workers)
    meter = ConfusionMeter()
    for x, y, _ in dl:
        prob = torch.sigmoid(model(x.to(device))).cpu()
        meter.update(prob >= 0.5, y >= 0.5)
    return meter.compute()


def conditions(include_degraded=True):
    yield "clean", "clean", 0, None
    if not include_degraded:
        return
    for kind, levels in TEST_DEGRADATIONS.items():
        for level in levels:
            yield f"{kind}={level}", kind, level, kind


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/levir256")
    ap.add_argument("--baseline", default="results/baseline/baseline.json")
    ap.add_argument("--unet", default="checkpoints/unet/best.pt")
    ap.add_argument("--unet-aug", default="checkpoints/unet_aug/best.pt")
    ap.add_argument("--target", choices=["B", "both"], default="B",
                    help="degrade only the after image (B) or both images")
    ap.add_argument("--clean-only", action="store_true")
    ap.add_argument("--out", default="results/metrics.csv")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = get_device(args.device)
    methods = {}
    if Path(args.baseline).exists():
        methods["diff"] = load_json(args.baseline)
    else:
        print(f"[skip] baseline: {args.baseline} not found (run scripts/baseline_diff.py)")
    for name, path in (("unet", args.unet), ("unet_aug", args.unet_aug)):
        if Path(path).exists():
            methods[name] = load_unet(path, device)
        else:
            print(f"[skip] {name}: {path} not found")
    if not methods:
        raise SystemExit("Nothing to evaluate.")

    rows = []
    conds = list(conditions(not args.clean_only))
    for cond, kind, level, deg_kind in tqdm(conds, desc="conditions"):
        degradation = None if deg_kind is None else (kind, level, args.target)
        for name, m in methods.items():
            if name == "diff":
                res = baseline_diff.evaluate(args.data, "test", m["threshold_bin"], m["smooth"],
                                             degradation=degradation)
            else:
                res = eval_unet(m, args.data, degradation, device, args.batch_size, args.workers)
            rows.append({"method": name, "condition": cond, "kind": kind, "level": level,
                         **{k: f"{res[k]:.5f}" for k in ("precision", "recall", "f1", "iou", "oa")}})
            tqdm.write(f"{cond:16s} {name:9s} F1={res['f1']:.4f} IoU={res['iou']:.4f}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
