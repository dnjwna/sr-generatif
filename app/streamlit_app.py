"""Streamlit demo: bicubic vs Real-ESRNet vs Real-ESRGAN on satellite imagery, with land-use prediction.

Model sources, in order:
  1. Hugging Face Hub repo in the secret/env HF_REPO_ID (files written by scripts/export_for_app.py)
  2. A local folder in MODEL_DIR (default: app/models) with the same file names
  3. Fallback: the official, not fine-tuned Real-ESRGAN checkpoints; no classifier
"""
from __future__ import annotations

import io
import os
import sys
import time
from pathlib import Path

import numpy as np
import streamlit as st
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from srgen.archs import build_generator  # noqa: E402
from srgen.classifier import build_classifier, predict_proba  # noqa: E402
from srgen.degrade import bicubic_resize, degrade_a, degrade_b, upsample_bicubic  # noqa: E402
from srgen.metrics import psnr_y, ssim_y  # noqa: E402
from srgen.utils import img_to_tensor, tensor_to_img  # noqa: E402
from srgen.weights import load_official  # noqa: E402

APP_FILES = {"esrnet": "realesrnet_ucmerced.pth", "esrgan": "realesrgan_ucmerced.pth", "classifier": "classifier_resnet18.pth"}
MAX_LR_SIDE = 128   # keeps CPU inference to a few seconds per model on Community Cloud
HR_SIDE = 256

torch.set_num_threads(max(1, min(2, os.cpu_count() or 1)))
st.set_page_config(page_title="Super-Resolusi Generatif · Citra Satelit", layout="wide")


def setting(name: str, default: str | None = None) -> str | None:
    try:
        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:  # no secrets.toml locally
        pass
    return os.environ.get(name, default)


def _resolve_files() -> tuple[dict[str, Path | None], str]:
    repo = setting("HF_REPO_ID")
    if repo:
        from huggingface_hub import hf_hub_download

        token = setting("HF_TOKEN")
        files = {k: Path(hf_hub_download(repo, f, token=token)) for k, f in APP_FILES.items()}
        return files, f"Hugging Face Hub · {repo}"
    local = Path(setting("MODEL_DIR", str(ROOT / "app" / "models")))
    files = {k: (local / f if (local / f).exists() else None) for k, f in APP_FILES.items()}
    if files["esrnet"] and files["esrgan"]:
        return files, f"folder lokal · {local}"
    return {k: None for k in APP_FILES}, "bobot resmi Real-ESRGAN (belum fine-tune)"


@st.cache_resource(show_spinner="Memuat model...")
def load_models():
    files, source = _resolve_files()
    nets = {}
    for key, official in (("esrnet", "RealESRNet_x4plus"), ("esrgan", "RealESRGAN_x4plus")):
        net = build_generator()
        if files[key] is not None:
            state = torch.load(files[key], map_location="cpu", weights_only=True)
            net.load_state_dict({k: v.float() for k, v in state.items()})
        else:
            load_official(net, official, cache_dir=ROOT / "weights")
        nets[key] = net.eval()
    classifier, classes = None, None
    if files["classifier"] is not None:
        ckpt = torch.load(files["classifier"], map_location="cpu", weights_only=False)
        classes = list(ckpt["classes"])
        classifier = build_classifier(len(classes), pretrained=False)
        classifier.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ckpt["model"].items()})
        classifier.eval()
    return nets, classifier, classes, source


def center_crop(img: np.ndarray, side: int) -> np.ndarray:
    h, w = img.shape[:2]
    side = min(side, h, w)
    y, x = (h - side) // 2, (w - side) // 2
    return img[y:y + side, x:x + side]


def to_multiple_of(img: np.ndarray, m: int) -> np.ndarray:
    h, w = img.shape[:2]
    return img[: h - h % m, : w - w % m]


@torch.inference_mode()
def run_sr(net: torch.nn.Module, lr: np.ndarray) -> tuple[np.ndarray, float]:
    t0 = time.perf_counter()
    out = net(img_to_tensor(lr).unsqueeze(0))[0]
    return tensor_to_img(out), time.perf_counter() - t0


@torch.inference_mode()
def top_k(classifier, classes, img: np.ndarray, k: int = 3) -> list[tuple[str, float]]:
    if img.shape[:2] != (HR_SIDE, HR_SIDE):
        img = bicubic_resize(img, (HR_SIDE, HR_SIDE))
    probs = predict_proba(classifier, img_to_tensor(img).unsqueeze(0))[0]
    vals, idx = probs.topk(min(k, len(classes)))
    return [(classes[int(i)], float(v)) for v, i in zip(vals, idx)]


def png_bytes(img: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="PNG")
    return buf.getvalue()


def label(name: str) -> str:
    return name.replace("_", " ").title()


# ------------------------------------------------------------------ UI
st.title("Super-resolusi generatif untuk citra satelit")
st.caption("Bandingkan upsampling bicubic, Real-ESRNet (regresi, loss L1) dan Real-ESRGAN (GAN) pada skala ×4, "
           "lalu lihat prediksi kelas tutupan lahan dari classifier ResNet-18 yang dilatih di citra HR.")

nets, classifier, classes, source = load_models()

with st.sidebar:
    st.subheader("Model")
    st.write(f"Sumber bobot: **{source}**")
    if classifier is None:
        st.info("Classifier belum tersedia, jadi prediksi kelas tidak ditampilkan.")
    st.subheader("Input")
    mode = st.radio("Jenis citra yang di-upload",
                    ["Citra HR: simulasikan LR ×4", "Citra sudah resolusi rendah"],
                    help="Mode simulasi menurunkan resolusi citra HR dulu, lalu membandingkan hasil SR dengan aslinya.")
    simulate = mode.startswith("Citra HR")
    if simulate:
        deg = st.selectbox("Degradasi", ["B: blur + noise + JPEG", "A: bicubic"], index=0)
        seed = st.number_input("Seed degradasi B", min_value=0, max_value=2**31 - 1, value=2026, step=1)
    st.caption(f"Citra dipotong di tengah: HR maks {HR_SIDE}px, LR maks {MAX_LR_SIDE}px, agar inferensi CPU tetap cepat.")

uploaded = st.file_uploader("Upload citra (PNG, JPG, TIF)", type=["png", "jpg", "jpeg", "tif", "tiff"])
if uploaded is None:
    st.info("Upload citra untuk mulai. Untuk demo, pakai citra dari split test UC Merced dengan mode simulasi.")
    st.stop()

try:
    raw = np.array(Image.open(uploaded).convert("RGB"))
except Exception as exc:
    st.error(f"File tidak bisa dibaca sebagai gambar: {exc}")
    st.stop()

hr = None
if simulate:
    hr = to_multiple_of(center_crop(raw, HR_SIDE), 4)
    if min(hr.shape[:2]) < 16:
        st.error("Citra terlalu kecil untuk disimulasikan.")
        st.stop()
    lr = degrade_a(hr) if deg.startswith("A") else degrade_b(hr, np.random.default_rng(int(seed)))
else:
    lr = center_crop(raw, MAX_LR_SIDE)
    if max(raw.shape[:2]) > MAX_LR_SIDE:
        st.warning(f"Citra lebih besar dari {MAX_LR_SIDE}px; yang diproses hanya potongan tengah {lr.shape[1]}×{lr.shape[0]}.")

outputs = {"Bicubic": (upsample_bicubic(lr), 0.0)}
with st.spinner("Menjalankan Real-ESRNet..."):
    outputs["Real-ESRNet (L1)"] = run_sr(nets["esrnet"], lr)
with st.spinner("Menjalankan Real-ESRGAN..."):
    outputs["Real-ESRGAN (GAN)"] = run_sr(nets["esrgan"], lr)

st.subheader(f"Input LR {lr.shape[1]}×{lr.shape[0]} → output ×4")
cols = st.columns(len(outputs) + (1 if hr is not None else 0) + 1)
with cols[0]:
    st.image(Image.fromarray(lr).resize((lr.shape[1] * 4, lr.shape[0] * 4), Image.Resampling.NEAREST),
             caption="Input LR (diperbesar nearest)", width="stretch")
for col, (name, (img, secs)) in zip(cols[1:], outputs.items()):
    with col:
        st.image(img, caption=name + (f" · {secs:.1f} dtk" if secs else ""), width="stretch")
        if hr is not None and img.shape == hr.shape:
            st.caption(f"PSNR {psnr_y(img, hr):.2f} dB · SSIM {ssim_y(img, hr):.3f}")
        if classifier is not None:
            for cls, p in top_k(classifier, classes, img):
                st.progress(p, text=f"{label(cls)} · {p:.0%}")
        st.download_button("Unduh PNG", png_bytes(img), file_name=f"{name.split()[0].lower()}.png",
                           mime="image/png", key=f"dl-{name}")
if hr is not None:
    with cols[-1]:
        st.image(hr, caption="HR asli (referensi)", width="stretch")
        if classifier is not None:
            for cls, p in top_k(classifier, classes, hr):
                st.progress(p, text=f"{label(cls)} · {p:.0%}")

st.divider()
st.caption("Catatan: detail pada output Real-ESRGAN adalah tebakan model generatif, bukan informasi baru dari sensor. "
           "Bandingkan dengan citra HR asli sebelum menarik kesimpulan.")
