"""Dataset scanning, stratified splits and PyTorch datasets."""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .degrade import degrade_a, degrade_b
from .utils import IMG_EXTS, img_to_tensor, load_rgb

HR_SIZE = 256
LR_SIZE = HR_SIZE // 4


# ---------------------------------------------------------------- scanning

def scan_class_folders(root: str | Path) -> dict[str, list[Path]]:
    """Find every folder under `root` that directly contains images; folder name = class.

    Works for the UC Merced layout (UCMerced_LandUse/Images/<class>/*.tif) and for
    Kaggle mirrors that drop the 'Images' level.
    """
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"Dataset root not found: {root}")
    by_class: dict[str, list[Path]] = defaultdict(list)
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in IMG_EXTS:
            by_class[path.parent.name].append(path)
    if not by_class:
        raise FileNotFoundError(f"No images found under {root}")
    return dict(sorted(by_class.items()))


def pixel_hash(img: np.ndarray) -> str:
    return hashlib.sha256(img.tobytes() + str(img.shape).encode()).hexdigest()


def to_hr(img: np.ndarray, size: int = HR_SIZE) -> tuple[np.ndarray, bool]:
    """Bring an image to size x size. Returns (image, was_resized).

    UC Merced is mostly 256x256; a few images are slightly smaller. Those are
    resized with antialiased bicubic interpolation and reported in splits.json.
    """
    if img.shape[:2] == (size, size):
        return img, False
    from .degrade import bicubic_resize

    return bicubic_resize(img, (size, size)), True


def stratified_split(items: dict[str, list[str]], ratios=(0.7, 0.1, 0.2), seed: int = 2026) -> dict[str, list[tuple[str, str]]]:
    """Split image ids per class into train/val/test with the given ratios."""
    if abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError("ratios must sum to 1")
    rng = np.random.default_rng(seed)
    splits: dict[str, list[tuple[str, str]]] = {"train": [], "val": [], "test": []}
    for cls, ids in sorted(items.items()):
        ids = sorted(ids)
        order = rng.permutation(len(ids))
        n = len(ids)
        n_train = int(round(n * ratios[0]))
        n_val = int(round(n * ratios[1]))
        parts = {
            "train": order[:n_train],
            "val": order[n_train:n_train + n_val],
            "test": order[n_train + n_val:],
        }
        for split, idx in parts.items():
            splits[split].extend((cls, ids[i]) for i in idx)
    return splits


# ---------------------------------------------------------------- metadata

class SplitInfo:
    """Reads <data_dir>/splits.json written by scripts/prepare_data.py."""

    def __init__(self, data_dir: str | Path) -> None:
        self.data_dir = Path(data_dir)
        meta_path = self.data_dir / "splits.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"{meta_path} missing. Run scripts/prepare_data.py first.")
        self.meta = json.loads(meta_path.read_text())
        self.classes: list[str] = self.meta["classes"]
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}

    def items(self, split: str) -> list[tuple[str, str]]:
        return [tuple(x) for x in self.meta["splits"][split]]

    def hr_path(self, split: str, cls: str, name: str) -> Path:
        return self.data_dir / "hr" / split / cls / f"{name}.png"

    def lr_path(self, degradation: str, split: str, cls: str, name: str) -> Path:
        return self.data_dir / f"lr_{degradation.upper()}" / split / cls / f"{name}.png"


# ---------------------------------------------------------------- datasets

class SRTrainDataset(Dataset):
    """HR crops from the train split with LR inputs synthesised on the fly.

    Degradation B draws new parameters every time an item is read, seeded from
    torch's RNG so runs are reproducible under a fixed DataLoader generator.
    """

    def __init__(self, data_dir: str | Path, degradation: str, patch_size: int = HR_SIZE,
                 augment: bool = True, split: str = "train") -> None:
        if patch_size % 4 or patch_size > HR_SIZE:
            raise ValueError("patch_size must be a multiple of 4 and <= 256")
        self.info = SplitInfo(data_dir)
        self.items = self.info.items(split)
        self.split = split
        self.degradation = degradation.upper()
        self.patch_size = patch_size
        self.augment = augment

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        cls, name = self.items[idx]
        hr = load_rgb(self.info.hr_path(self.split, cls, name))
        seed = int(torch.randint(0, 2**31 - 1, (1,)).item())
        rng = np.random.default_rng(seed)

        p = self.patch_size
        if p < HR_SIZE:
            y = int(rng.integers(0, HR_SIZE - p + 1)) // 4 * 4
            x = int(rng.integers(0, HR_SIZE - p + 1)) // 4 * 4
            hr = hr[y:y + p, x:x + p]
        if self.augment:
            if rng.random() < 0.5:
                hr = hr[:, ::-1]
            if rng.random() < 0.5:
                hr = hr[::-1, :]
            hr = np.rot90(hr, k=int(rng.integers(0, 4)))
        hr = np.ascontiguousarray(hr)
        lr = degrade_a(hr) if self.degradation == "A" else degrade_b(hr, rng)
        return img_to_tensor(lr), img_to_tensor(hr)


class SRPairDataset(Dataset):
    """Fixed (pre-generated) LR/HR pairs for validation and testing."""

    def __init__(self, data_dir: str | Path, degradation: str, split: str, limit: int | None = None) -> None:
        self.info = SplitInfo(data_dir)
        self.items = self.info.items(split)[:limit] if limit else self.info.items(split)
        self.split = split
        self.degradation = degradation.upper()

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        cls, name = self.items[idx]
        lr = load_rgb(self.info.lr_path(self.degradation, self.split, cls, name))
        hr = load_rgb(self.info.hr_path(self.split, cls, name))
        return img_to_tensor(lr), img_to_tensor(hr), self.info.class_to_idx[cls], f"{cls}/{name}"


class ClassifyDataset(Dataset):
    """HR images with labels, for training/validating the land-use classifier."""

    def __init__(self, data_dir: str | Path, split: str, transform=None) -> None:
        self.info = SplitInfo(data_dir)
        self.items = self.info.items(split)
        self.split = split
        self.transform = transform

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        cls, name = self.items[idx]
        x = img_to_tensor(load_rgb(self.info.hr_path(self.split, cls, name)))
        if self.transform is not None:
            x = self.transform(x)
        return x, self.info.class_to_idx[cls]
