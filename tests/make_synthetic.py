"""Create a tiny synthetic dataset in the UC Merced layout (for offline smoke tests only)."""
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

out = Path(sys.argv[1] if len(sys.argv) > 1 else "smoke/raw") / "Images"
rng = np.random.default_rng(0)
for ci, cls in enumerate(["agricultural", "beach", "buildings"]):
    (out / cls).mkdir(parents=True, exist_ok=True)
    for i in range(12):
        h = 247 if i == 5 else 256  # a few UC Merced images are not 256x256
        yy, xx = np.mgrid[0:h, 0:256]
        f = [8, 24, 60][ci] * (1 + 0.2 * rng.random())
        base = np.sin(xx / f * np.pi + rng.random() * 6) * np.cos(yy / (f * 1.3)) * 60 + 128
        img = np.stack([base + rng.normal(0, 10, base.shape) + ci * 20, base * 0.8 + 40, 255 - base], -1)
        Image.fromarray(img.clip(0, 255).astype(np.uint8)).save(out / cls / f"{cls}{i:02d}.tif")
shutil.copy(out / "beach" / "beach00.tif", out / "beach" / "beach99.tif")  # exact duplicate
print(f"synthetic dataset -> {out}")
