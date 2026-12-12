"""Losses for Real-ESRNet (L1) and Real-ESRGAN (L1 + perceptual + adversarial).

Weights follow the official Real-ESRGAN fine-tuning config
(options/finetune_realesrgan_x4plus.yml): pixel 1.0, perceptual 1.0, GAN 0.1,
VGG19 layers conv1_2..conv5_4 weighted 0.1/0.1/1/1/1, L1 criterion.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

# Index of each pre-activation conv layer in torchvision's vgg19().features
VGG19_LAYER_INDEX = {
    "conv1_1": 0, "conv1_2": 2,
    "conv2_1": 5, "conv2_2": 7,
    "conv3_1": 10, "conv3_2": 12, "conv3_3": 14, "conv3_4": 16,
    "conv4_1": 19, "conv4_2": 21, "conv4_3": 23, "conv4_4": 25,
    "conv5_1": 28, "conv5_2": 30, "conv5_3": 32, "conv5_4": 34,
}
DEFAULT_PERCEPTUAL_LAYERS = {"conv1_2": 0.1, "conv2_2": 0.1, "conv3_4": 1.0, "conv4_4": 1.0, "conv5_4": 1.0}


class PerceptualLoss(nn.Module):
    """L1 distance between VGG19 features of SR and HR (inputs in [0, 1])."""

    def __init__(self, layer_weights: dict[str, float] | None = None, pretrained: bool = True) -> None:
        super().__init__()
        from torchvision.models import VGG19_Weights, vgg19

        self.layer_weights = dict(layer_weights or DEFAULT_PERCEPTUAL_LAYERS)
        unknown = set(self.layer_weights) - set(VGG19_LAYER_INDEX)
        if unknown:
            raise ValueError(f"Unknown VGG layers: {sorted(unknown)}")
        last = max(VGG19_LAYER_INDEX[n] for n in self.layer_weights)
        weights = VGG19_Weights.IMAGENET1K_V1 if pretrained else None
        self.features = vgg19(weights=weights).features[: last + 1].eval()
        for p in self.features.parameters():
            p.requires_grad_(False)
        self.taps = {VGG19_LAYER_INDEX[n]: n for n in self.layer_weights}
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def _extract(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        x = (x - self.mean) / self.std
        feats = {}
        for i, layer in enumerate(self.features):
            x = layer(x)
            if i in self.taps:
                feats[self.taps[i]] = x
        return feats

    def forward(self, sr: torch.Tensor, hr: torch.Tensor) -> torch.Tensor:
        f_sr = self._extract(sr)
        with torch.no_grad():
            f_hr = self._extract(hr.detach())
        loss = sr.new_zeros(())
        for name, w in self.layer_weights.items():
            loss = loss + w * F.l1_loss(f_sr[name], f_hr[name])
        return loss

    def train(self, mode: bool = True):  # VGG stays in eval mode
        super().train(mode)
        self.features.eval()
        return self


def gan_loss(logits: torch.Tensor, target_is_real: bool) -> torch.Tensor:
    """Vanilla GAN loss (binary cross-entropy on logits)."""
    target = torch.ones_like(logits) if target_is_real else torch.zeros_like(logits)
    return F.binary_cross_entropy_with_logits(logits, target)
