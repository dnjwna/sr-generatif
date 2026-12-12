"""ResNet-18 land-use classifier (C0). Input: float NCHW RGB in [0, 1], 256x256."""
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def normalize(x: torch.Tensor) -> torch.Tensor:
    return (x - IMAGENET_MEAN.to(x.device, x.dtype)) / IMAGENET_STD.to(x.device, x.dtype)


def build_classifier(num_classes: int, pretrained: bool = True) -> nn.Module:
    from torchvision.models import ResNet18_Weights, resnet18

    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def load_classifier(path: str | Path, device: torch.device | str = "cpu") -> tuple[nn.Module, list[str]]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    classes = list(ckpt["classes"])
    model = build_classifier(len(classes), pretrained=False)
    model.load_state_dict({k: v.float() for k, v in ckpt["model"].items()})
    return model.to(device).eval(), classes


@torch.no_grad()
def predict_proba(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Softmax probabilities for a batch in [0, 1]."""
    return torch.softmax(model(normalize(x)), dim=1)
