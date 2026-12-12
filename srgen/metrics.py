"""Image-quality metrics and statistical tests.

PSNR and SSIM are computed on the Y channel (ITU-R BT.601) after cropping
`crop` pixels from each border, the convention used in SR papers and BasicSR.
"""
from __future__ import annotations

import numpy as np
import torch
from scipy.stats import binomtest
from skimage.metrics import structural_similarity

DEFAULT_CROP = 4


def rgb_to_y(img: np.ndarray) -> np.ndarray:
    """uint8 RGB -> float64 Y in [16, 235] (BT.601, MATLAB rgb2ycbcr)."""
    x = img.astype(np.float64) / 255.0
    return 16.0 + 65.481 * x[..., 0] + 128.553 * x[..., 1] + 24.966 * x[..., 2]


def _crop(a: np.ndarray, crop: int) -> np.ndarray:
    return a[crop:-crop, crop:-crop] if crop > 0 else a


def psnr_y(sr: np.ndarray, hr: np.ndarray, crop: int = DEFAULT_CROP) -> float:
    a, b = _crop(rgb_to_y(sr), crop), _crop(rgb_to_y(hr), crop)
    mse = np.mean((a - b) ** 2)
    if mse == 0:
        return float("inf")
    return float(10.0 * np.log10(255.0**2 / mse))


def ssim_y(sr: np.ndarray, hr: np.ndarray, crop: int = DEFAULT_CROP) -> float:
    a, b = _crop(rgb_to_y(sr), crop), _crop(rgb_to_y(hr), crop)
    return float(structural_similarity(a, b, data_range=255.0, gaussian_weights=True, sigma=1.5,
                                       use_sample_covariance=False))


class LPIPSMetric:
    """LPIPS (AlexNet backbone). Lower is better. Inputs: float NCHW in [0, 1]."""

    def __init__(self, device: torch.device, pretrained_backbone: bool = True) -> None:
        import lpips

        self.model = lpips.LPIPS(net="alex", pnet_rand=not pretrained_backbone, verbose=False).to(device).eval()
        self.device = device

    @torch.no_grad()
    def __call__(self, sr: torch.Tensor, hr: torch.Tensor) -> torch.Tensor:
        sr = sr.to(self.device).clamp(0, 1) * 2 - 1
        hr = hr.to(self.device).clamp(0, 1) * 2 - 1
        return self.model(sr, hr).flatten().cpu()


# ---------------------------------------------------------------- statistics

def mcnemar_exact(correct_a: np.ndarray, correct_b: np.ndarray) -> dict[str, float]:
    """Exact McNemar test on paired correctness vectors.

    b = A right & B wrong, c = A wrong & B right; p from a two-sided binomial test.
    """
    correct_a = np.asarray(correct_a, bool)
    correct_b = np.asarray(correct_b, bool)
    b = int(np.sum(correct_a & ~correct_b))
    c = int(np.sum(~correct_a & correct_b))
    p = 1.0 if b + c == 0 else float(binomtest(min(b, c), b + c, 0.5, alternative="two-sided").pvalue)
    return {"a_only_correct": b, "b_only_correct": c, "p_value": p}


def bootstrap_diff_ci(correct_a: np.ndarray, correct_b: np.ndarray, n_boot: int = 10_000,
                      alpha: float = 0.05, seed: int = 0) -> tuple[float, float, float]:
    """Paired bootstrap CI for accuracy(A) - accuracy(B). Returns (diff, low, high)."""
    a = np.asarray(correct_a, float)
    b = np.asarray(correct_b, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    diffs = a[idx].mean(1) - b[idx].mean(1)
    lo, hi = np.quantile(diffs, [alpha / 2, 1 - alpha / 2])
    return float(a.mean() - b.mean()), float(lo), float(hi)


def bootstrap_mean_ci(values: np.ndarray, n_boot: int = 10_000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    v = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), size=(n_boot, len(v)))].mean(1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def holm_adjust(pvalues: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values (same order as the input)."""
    m = len(pvalues)
    order = np.argsort(pvalues)
    adjusted = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted.tolist()
