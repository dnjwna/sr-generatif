"""Build the experiment dataset from raw UC Merced Land Use images.

Outputs (under --out):
  hr/{train,val,test}/<class>/<name>.png      256x256 HR images
  lr_A/{val,test}/<class>/<name>.png          64x64, bicubic (degradation A)
  lr_B/{val,test}/<class>/<name>.png          64x64, blur+noise+JPEG (degradation B), fixed seed
  splits.json                                 classes, split membership, resize and duplicate report

Training LR images are not stored: train_sr.py synthesises them on the fly.

Example:
  python scripts/prepare_data.py --src /kaggle/input/ucmerced/UCMerced_LandUse/Images --out data
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from srgen.data import HR_SIZE, pixel_hash, scan_class_folders, stratified_split, to_hr  # noqa: E402
from srgen.degrade import degrade_a, degrade_b  # noqa: E402
from srgen.utils import load_rgb, save_rgb, write_json  # noqa: E402


def stable_seed(base: int, key: str) -> int:
    """Seed that depends only on the base seed and the image id (order-independent)."""
    h = 2166136261
    for ch in key.encode():
        h = ((h ^ ch) * 16777619) & 0xFFFFFFFF
    return (base * 1_000_003 + h) % (2**32)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="Folder containing one sub-folder of images per class")
    ap.add_argument("--out", default="data", help="Output folder")
    ap.add_argument("--seed", type=int, default=2026, help="Seed for the split and for degradation B")
    ap.add_argument("--ratios", type=float, nargs=3, default=(0.7, 0.1, 0.2))
    ap.add_argument("--force", action="store_true", help="Overwrite an existing output folder")
    args = ap.parse_args()

    out = Path(args.out)
    if (out / "splits.json").exists() and not args.force:
        sys.exit(f"{out}/splits.json already exists. Use --force to rebuild.")

    by_class = scan_class_folders(args.src)
    print(f"[prepare] {sum(len(v) for v in by_class.values())} images in {len(by_class)} classes")

    # Load once, normalise size, find exact duplicates (by pixel content).
    images: dict[tuple[str, str], np.ndarray] = {}
    resized: list[str] = []
    seen: dict[str, str] = {}
    duplicates: list[dict[str, str]] = []
    ids_by_class: dict[str, list[str]] = {}
    for cls, paths in by_class.items():
        ids_by_class[cls] = []
        for p in paths:
            img, was_resized = to_hr(load_rgb(p), HR_SIZE)
            key = f"{cls}/{p.stem}"
            if was_resized:
                resized.append(key)
            digest = pixel_hash(img)
            if digest in seen:
                duplicates.append({"dropped": key, "duplicate_of": seen[digest]})
                continue
            seen[digest] = key
            images[(cls, p.stem)] = img
            ids_by_class[cls].append(p.stem)

    splits = stratified_split(ids_by_class, tuple(args.ratios), args.seed)
    for split, items in splits.items():
        for cls, name in items:
            save_rgb(images[(cls, name)], out / "hr" / split / cls / f"{name}.png")
        print(f"[prepare] {split}: {len(items)} images")

    for split in ("val", "test"):
        for cls, name in splits[split]:
            hr = images[(cls, name)]
            save_rgb(degrade_a(hr), out / "lr_A" / split / cls / f"{name}.png")
            rng = np.random.default_rng(stable_seed(args.seed, f"{split}/{cls}/{name}"))
            save_rgb(degrade_b(hr, rng), out / "lr_B" / split / cls / f"{name}.png")

    meta = {
        "source": str(Path(args.src).resolve()),
        "seed": args.seed,
        "ratios": list(args.ratios),
        "hr_size": HR_SIZE,
        "classes": sorted(ids_by_class),
        "counts": {k: len(v) for k, v in splits.items()},
        "resized_to_hr_size": resized,
        "duplicates_dropped": duplicates,
        "splits": {k: [list(x) for x in v] for k, v in splits.items()},
    }
    write_json(meta, out / "splits.json")
    print(f"[prepare] resized {len(resized)} images to {HR_SIZE}x{HR_SIZE}; dropped {len(duplicates)} exact duplicates")
    print(f"[prepare] done -> {out.resolve()}")


if __name__ == "__main__":
    main()
