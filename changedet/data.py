"""LEVIR-CD dataset loading.

Expected layout (after scripts/prepare_data.py):
    <root>/<split>/A/<name>.png      before image (RGB)
    <root>/<split>/B/<name>.png      after image (RGB)
    <root>/<split>/label/<name>.png  binary mask (0 = no change, 255 = change)
"""
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .degrade import apply_degradation, random_quality_augment

# ImageNet statistics; reasonable for RGB aerial imagery.
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def load_rgb(path) -> np.ndarray:
    return np.array(Image.open(path).convert("RGB"))


def load_mask(path) -> np.ndarray:
    return (np.array(Image.open(path).convert("L")) > 127).astype(np.uint8)


def list_names(root, split):
    names = sorted(p.name for p in (Path(root) / split / "A").glob("*.png"))
    if not names:
        raise FileNotFoundError(f"No images found in {Path(root) / split / 'A'}")
    return names


def to_tensor(img: np.ndarray) -> torch.Tensor:
    x = (img.astype(np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(x.transpose(2, 0, 1).copy())


class LevirCD(Dataset):
    """Returns (x, y, name) where x is the 6-channel concatenation [before, after]
    and y is a (1, H, W) float mask.

    Args:
        geometric_aug: random flips / 90-degree rotations, applied identically to
            both images and the mask (training only).
        quality_aug: random brightness / blur / JPEG, applied independently to each
            image (training only; this is the experimental variable).
        degradation: optional (kind, level, target) for the controlled robustness
            test, where target is "B" (after image only) or "both".
    """

    def __init__(self, root, split, geometric_aug=False, quality_aug=False,
                 quality_p=0.5, degradation=None, seed=0):
        self.root = Path(root)
        self.split = split
        self.names = list_names(root, split)
        self.geometric_aug = geometric_aug
        self.quality_aug = quality_aug
        self.quality_p = quality_p
        self.degradation = degradation
        self.seed = seed
        self._rng = None

    def __len__(self):
        return len(self.names)

    def _get_rng(self):
        # One generator per worker process so workers don't repeat each other.
        if self._rng is None:
            info = torch.utils.data.get_worker_info()
            wid = info.id if info is not None else 0
            self._rng = np.random.default_rng(self.seed + 1000 * wid + torch.initial_seed() % 100000)
        return self._rng

    def load_raw(self, idx):
        name = self.names[idx]
        a = load_rgb(self.root / self.split / "A" / name)
        b = load_rgb(self.root / self.split / "B" / name)
        m = load_mask(self.root / self.split / "label" / name)
        return a, b, m, name

    def __getitem__(self, idx):
        a, b, m, name = self.load_raw(idx)

        if self.degradation is not None:
            kind, level, target = self.degradation
            b = apply_degradation(b, kind, level)
            if target == "both":
                a = apply_degradation(a, kind, level)

        if self.geometric_aug or self.quality_aug:
            rng = self._get_rng()
            if self.geometric_aug:
                k = int(rng.integers(0, 4))
                a, b, m = (np.rot90(t, k) for t in (a, b, m))
                if rng.random() < 0.5:
                    a, b, m = (t[:, ::-1] for t in (a, b, m))
                if rng.random() < 0.5:
                    a, b, m = (t[::-1, :] for t in (a, b, m))
                a, b, m = (np.ascontiguousarray(t) for t in (a, b, m))
            if self.quality_aug:
                a = random_quality_augment(a, rng, self.quality_p)
                b = random_quality_augment(b, rng, self.quality_p)

        x = torch.cat([to_tensor(a), to_tensor(b)], dim=0)
        y = torch.from_numpy(m.astype(np.float32))[None]
        return x, y, name
