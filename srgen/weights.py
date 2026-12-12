"""Download and load the official Real-ESRGAN checkpoints."""
from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

import torch
from torch import nn

OFFICIAL_WEIGHTS = {
    "RealESRNet_x4plus": {
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.1/RealESRNet_x4plus.pth",
        "sha256": "a820b9bde89a874d7599d545567308ce6c128fc8754a53208eda016d40aa81df",
        "key": "params_ema",
    },
    "RealESRGAN_x4plus": {
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
        "sha256": "4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1",
        "key": "params_ema",
    },
    "RealESRGAN_x4plus_netD": {
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.3/RealESRGAN_x4plus_netD.pth",
        "sha256": "afc291719bf0a8bd25ba2b4afbbc5fc0634382dac111d3e1d3a7240d32dfd33a",
        "key": "params",
    },
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_official(name: str, cache_dir: str | Path = "weights") -> Path:
    """Return a local path to an official checkpoint, downloading and verifying it if needed."""
    if name not in OFFICIAL_WEIGHTS:
        raise KeyError(f"Unknown checkpoint '{name}'. Choose from {sorted(OFFICIAL_WEIGHTS)}")
    info = OFFICIAL_WEIGHTS[name]
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{name}.pth"
    if path.exists() and _sha256(path) == info["sha256"]:
        return path
    tmp = path.with_suffix(".part")
    print(f"[weights] downloading {name} from {info['url']}")
    try:
        urllib.request.urlretrieve(info["url"], tmp)
    except Exception as exc:  # network errors surface with a clear message
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Could not download {name}: {exc}. Put the file at {path} manually.") from exc
    digest = _sha256(tmp)
    if digest != info["sha256"]:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Checksum mismatch for {name}: got {digest}, expected {info['sha256']}")
    tmp.replace(path)
    return path


def load_state(model: nn.Module, path: str | Path, key: str | None = None, strict: bool = True) -> None:
    """Load a checkpoint into a model.

    Accepts official files ({'params_ema': ...} / {'params': ...}), this project's
    training checkpoints ({'net_g_ema': ...}) and plain state_dicts.
    """
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if key is not None:
        state = ckpt[key]
    else:
        for candidate in ("net_g_ema", "params_ema", "params", "net_g", "state_dict", "model"):
            if isinstance(ckpt, dict) and candidate in ckpt and isinstance(ckpt[candidate], dict):
                state = ckpt[candidate]
                break
        else:
            state = ckpt
    state = {k.removeprefix("module."): v for k, v in state.items()}
    model.load_state_dict(state, strict=strict)


def load_official(model: nn.Module, name: str, cache_dir: str | Path = "weights") -> None:
    path = fetch_official(name, cache_dir)
    load_state(model, path, key=OFFICIAL_WEIGHTS[name]["key"], strict=True)
