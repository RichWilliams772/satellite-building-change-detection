"""Create a tiny fake dataset in the LEVIR-CD layout, for testing the pipeline
without downloading anything. Each "after" image adds a few bright rectangles
("new buildings") to the "before" image plus some lighting noise.

Usage: python tests/make_synthetic_data.py --out smoke/LEVIR-CD --size 512 --n 4
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="smoke/LEVIR-CD")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--n", type=int, default=4, help="image pairs per split")
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    s = args.size
    for split in ("train", "val", "test"):
        for sub in ("A", "B", "label"):
            (Path(args.out) / split / sub).mkdir(parents=True, exist_ok=True)
        for i in range(args.n):
            base = rng.integers(60, 120, (s, s, 3)).astype(np.float32)
            a = base.copy()
            b = base * rng.uniform(0.9, 1.1)  # global lighting change (irrelevant)
            m = np.zeros((s, s), np.uint8)
            for _ in range(rng.integers(3, 8)):
                h, w = rng.integers(16, 64, 2)
                y, x = rng.integers(0, s - 64, 2)
                b[y:y + h, x:x + w] = rng.integers(180, 240)
                m[y:y + h, x:x + w] = 255
            name = f"{split}_{i + 1}.png"
            Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).save(Path(args.out) / split / "A" / name)
            Image.fromarray(np.clip(b, 0, 255).astype(np.uint8)).save(Path(args.out) / split / "B" / name)
            Image.fromarray(m).save(Path(args.out) / split / "label" / name)
    print(f"Synthetic dataset written to {args.out}")


if __name__ == "__main__":
    main()
