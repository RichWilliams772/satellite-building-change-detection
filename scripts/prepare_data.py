"""Crop LEVIR-CD 1024x1024 image pairs into non-overlapping patches.

The official train / val / test split is preserved: patches from one original
image always stay in that image's split.

Usage:
    python scripts/prepare_data.py --src data/LEVIR-CD --dst data/levir256 --size 256
"""
import argparse
from pathlib import Path

from PIL import Image
from tqdm import tqdm


def find_split_dir(src: Path, split: str) -> Path:
    """Return the folder holding A/, B/, label/ for a split. Tolerates the extra
    nesting some unzip tools create (e.g. train/train/A)."""
    direct = src / split
    if (direct / "A").is_dir():
        return direct
    for a_dir in sorted(direct.rglob("A")):
        if a_dir.is_dir() and (a_dir.parent / "label").is_dir():
            return a_dir.parent
    raise FileNotFoundError(f"Could not find {split}/A, {split}/B, {split}/label under {src}")


def crop_split(src: Path, dst: Path, split: str, size: int):
    split_dir = find_split_dir(src, split)
    names = sorted(p.name for p in (split_dir / "A").glob("*.png"))
    if not names:
        raise FileNotFoundError(f"No PNGs in {split_dir / 'A'} - check --src")
    for sub in ("A", "B", "label"):
        (dst / split / sub).mkdir(parents=True, exist_ok=True)
    n = 0
    for name in tqdm(names, desc=split):
        imgs = {sub: Image.open(split_dir / sub / name) for sub in ("A", "B", "label")}
        w, h = imgs["A"].size
        stem = Path(name).stem
        for top in range(0, h - size + 1, size):
            for left in range(0, w - size + 1, size):
                box = (left, top, left + size, top + size)
                out = f"{stem}_{top // size}_{left // size}.png"
                for sub, im in imgs.items():
                    im.crop(box).save(dst / split / sub / out)
                n += 1
    return len(names), n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/LEVIR-CD", help="unzipped LEVIR-CD root with train/val/test")
    ap.add_argument("--dst", default="data/levir256")
    ap.add_argument("--size", type=int, default=256)
    args = ap.parse_args()
    for split in ("train", "val", "test"):
        n_img, n_patch = crop_split(Path(args.src), Path(args.dst), split, args.size)
        print(f"{split}: {n_img} image pairs -> {n_patch} patches")


if __name__ == "__main__":
    main()
