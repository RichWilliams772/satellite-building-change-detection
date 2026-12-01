"""Train the 6-channel U-Net on LEVIR-CD patches.

Both U-Net experiments use this script with identical settings; the only
difference is the --quality-aug flag.

Usage:
    python scripts/train.py --data data/levir256 --out checkpoints/unet
    python scripts/train.py --data data/levir256 --out checkpoints/unet_aug --quality-aug
"""
import argparse
import csv
import time
from pathlib import Path

import _path  # noqa: F401
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from changedet.data import LevirCD
from changedet.metrics import ConfusionMeter
from changedet.unet import UNet, count_parameters
from changedet.utils import get_device, save_json, set_seed


def dice_loss(logits, target, eps=1.0):
    # Computed over the whole batch rather than per patch: many LEVIR-CD patches
    # contain no change, and per-patch Dice on an empty mask is unstable.
    p = torch.sigmoid(logits)
    inter = (p * target).sum()
    union = p.sum() + target.sum()
    return 1 - (2 * inter + eps) / (union + eps)


def loss_fn(logits, target):
    # BCE + Dice: Dice counteracts the strong class imbalance (few change pixels).
    return F.binary_cross_entropy_with_logits(logits, target) + dice_loss(logits, target)


@torch.no_grad()
def evaluate(model, loader, device, threshold=0.5):
    model.eval()
    meter = ConfusionMeter()
    for x, y, _ in loader:
        x = x.to(device, non_blocking=True)
        prob = torch.sigmoid(model(x)).cpu()
        meter.update(prob >= threshold, y >= 0.5)
    return meter.compute()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/levir256")
    ap.add_argument("--out", default="checkpoints/unet")
    ap.add_argument("--quality-aug", action="store_true",
                    help="random brightness / blur / JPEG augmentation during training")
    ap.add_argument("--quality-p", type=float, default=0.5)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--base", type=int, default=32, help="U-Net base channel width")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--no-amp", action="store_true", help="disable mixed precision on CUDA")
    ap.add_argument("--max-batches", type=int, default=0, help="debug: limit batches per epoch")
    ap.add_argument("--resume", action="store_true",
                    help="continue from <out>/last.pt if it exists (e.g. after a Colab disconnect)")
    args = ap.parse_args()

    set_seed(args.seed)
    device = get_device(args.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    save_json(vars(args), out / "config.json")

    train_ds = LevirCD(args.data, "train", geometric_aug=True,
                       quality_aug=args.quality_aug, quality_p=args.quality_p, seed=args.seed)
    val_ds = LevirCD(args.data, "val")
    pin = device.type == "cuda"
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                          num_workers=args.workers, pin_memory=pin, drop_last=True,
                          persistent_workers=args.workers > 0)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.workers, pin_memory=pin)

    model = UNet(in_channels=6, out_channels=1, base=args.base).to(device)
    print(f"Device: {device} | params: {count_parameters(model) / 1e6:.2f}M | "
          f"train patches: {len(train_ds)} | val patches: {len(val_ds)} | "
          f"quality aug: {args.quality_aug}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    use_amp = device.type == "cuda" and not args.no_amp
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    log_path = out / "log.csv"
    best_f1 = -1.0
    start_epoch = 1
    if args.resume and (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        if "optimizer" in ck:
            opt.load_state_dict(ck["optimizer"])
            sched.load_state_dict(ck["scheduler"])
            scaler.load_state_dict(ck["scaler"])
        best_f1 = ck.get("best_f1", ck["val"]["f1"])
        start_epoch = ck["epoch"] + 1
        torch.manual_seed(args.seed + ck["epoch"])
        # Drop log rows for epochs that were not checkpointed.
        if log_path.exists():
            with open(log_path) as f:
                rows = [r for r in csv.reader(f)]
            rows = rows[:1] + [r for r in rows[1:] if r and int(r[0]) <= ck["epoch"]]
            with open(log_path, "w", newline="") as f:
                csv.writer(f).writerows(rows)
        if start_epoch > args.epochs:
            print(f"Already trained for {ck['epoch']} epochs (best val F1 {best_f1:.4f}). Nothing to do.")
            return
        print(f"Resuming from epoch {start_epoch} (best val F1 so far {best_f1:.4f})")
    else:
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerow(["epoch", "lr", "train_loss", "val_precision", "val_recall",
                                    "val_f1", "val_iou", "seconds"])

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        t0 = time.time()
        total, n = 0.0, 0
        pbar = tqdm(train_dl, desc=f"epoch {epoch}/{args.epochs}", leave=False)
        for i, (x, y, _) in enumerate(pbar):
            if args.max_batches and i >= args.max_batches:
                break
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(x)
            loss = loss_fn(logits.float(), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += loss.item() * x.size(0)
            n += x.size(0)
            pbar.set_postfix(loss=f"{loss.item():.4f}")
        sched.step()

        val = evaluate(model, val_dl, device)
        secs = time.time() - t0
        lr = opt.param_groups[0]["lr"]
        print(f"epoch {epoch:3d} | loss {total / max(n, 1):.4f} | val F1 {val['f1']:.4f} "
              f"IoU {val['iou']:.4f} P {val['precision']:.4f} R {val['recall']:.4f} | {secs:.0f}s")
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch, f"{lr:.6g}", f"{total / max(n, 1):.5f}",
                                    f"{val['precision']:.5f}", f"{val['recall']:.5f}",
                                    f"{val['f1']:.5f}", f"{val['iou']:.5f}", f"{secs:.1f}"])

        is_best = val["f1"] > best_f1
        if is_best:
            best_f1 = val["f1"]
        state = {"model": model.state_dict(), "epoch": epoch, "val": val, "args": vars(args),
                 "best_f1": best_f1}
        if is_best:
            torch.save(state, out / "best.pt")
        # last.pt also carries optimiser state so training can resume after a disconnect.
        # Written to a temp file first so a disconnect mid-save can't corrupt it.
        state.update(optimizer=opt.state_dict(), scheduler=sched.state_dict(),
                     scaler=scaler.state_dict())
        torch.save(state, out / "last.pt.tmp")
        (out / "last.pt.tmp").replace(out / "last.pt")

    print(f"Done. Best val F1 = {best_f1:.4f}. Checkpoints in {out}")


if __name__ == "__main__":
    main()
