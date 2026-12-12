"""Degradation models used to synthesise LR inputs from HR images.

A: bicubic downsampling (the standard, "clean" SR setting).
B: first-order realistic degradation, a simplified version of the Real-ESRGAN
   pipeline: Gaussian blur -> bicubic downsampling -> Gaussian noise -> JPEG.

All functions take and return uint8 RGB arrays of shape (H, W, 3).
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

SCALE = 4


def bicubic_resize(img: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Antialiased bicubic resize (PIL). size is (width, height)."""
    return np.array(Image.fromarray(img).resize(size, Image.Resampling.BICUBIC))


def degrade_a(hr: np.ndarray, scale: int = SCALE) -> np.ndarray:
    """Degradation A: bicubic downsampling by `scale`."""
    h, w = hr.shape[:2]
    if h % scale or w % scale:
        raise ValueError(f"HR size {w}x{h} is not divisible by scale {scale}")
    return bicubic_resize(hr, (w // scale, h // scale))


@dataclass(frozen=True)
class DegradeBConfig:
    blur_sigma: tuple[float, float] = (0.2, 3.0)
    blur_kernel: int = 21
    noise_sigma: tuple[float, float] = (1.0, 25.0)  # on the 0-255 scale
    jpeg_quality: tuple[int, int] = (30, 95)
    scale: int = SCALE


def degrade_b(hr: np.ndarray, rng: np.random.Generator, cfg: DegradeBConfig = DegradeBConfig()) -> np.ndarray:
    """Degradation B: blur -> bicubic down -> Gaussian noise -> JPEG.

    Every parameter is drawn from `rng`, so a fixed seed gives a fixed LR image.
    """
    h, w = hr.shape[:2]
    if h % cfg.scale or w % cfg.scale:
        raise ValueError(f"HR size {w}x{h} is not divisible by scale {cfg.scale}")

    sigma = rng.uniform(*cfg.blur_sigma)
    k = cfg.blur_kernel
    img = cv2.GaussianBlur(hr, (k, k), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REFLECT_101)

    img = bicubic_resize(img, (w // cfg.scale, h // cfg.scale)).astype(np.float32)

    noise_sigma = rng.uniform(*cfg.noise_sigma)
    img = img + rng.normal(0.0, noise_sigma, size=img.shape).astype(np.float32)
    img = np.clip(np.rint(img), 0, 255).astype(np.uint8)

    quality = int(rng.integers(cfg.jpeg_quality[0], cfg.jpeg_quality[1] + 1))
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def degrade(hr: np.ndarray, kind: str, rng: np.random.Generator | None = None) -> np.ndarray:
    kind = kind.upper()
    if kind == "A":
        return degrade_a(hr)
    if kind == "B":
        if rng is None:
            raise ValueError("Degradation B needs an rng")
        return degrade_b(hr, rng)
    raise ValueError(f"Unknown degradation '{kind}' (expected 'A' or 'B')")


def upsample_bicubic(lr: np.ndarray, scale: int = SCALE) -> np.ndarray:
    """Bicubic upsampling baseline (E0)."""
    h, w = lr.shape[:2]
    return bicubic_resize(lr, (w * scale, h * scale))
