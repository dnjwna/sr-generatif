"""Package trained weights for the Streamlit app and (optionally) upload them to the Hugging Face Hub.

  python scripts/export_for_app.py \
      --esrnet runs/e1_realesrnet_B/best.pth --esrgan runs/e2_realesrgan_B/best.pth \
      --classifier runs/c0_resnet18/best.pth --out export
  python scripts/export_for_app.py ... --repo-id <user>/sr-generatif-ucmerced   # needs HF_TOKEN

Generator weights are stored in fp16 (about 33 MB each) and cast back to fp32 on load.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from srgen.archs import build_generator  # noqa: E402
from srgen.utils import write_json  # noqa: E402
from srgen.weights import load_state  # noqa: E402

APP_FILES = {"esrnet": "realesrnet_ucmerced.pth", "esrgan": "realesrgan_ucmerced.pth", "classifier": "classifier_resnet18.pth"}


def export_generator(src: str, dst: Path) -> None:
    net = build_generator()
    load_state(net, src)  # validates the architecture
    torch.save({k: v.half() for k, v in net.state_dict().items()}, dst)


def export_classifier(src: str, dst: Path) -> None:
    ckpt = torch.load(src, map_location="cpu", weights_only=False)
    torch.save({"model": {k: v.half() if v.is_floating_point() else v for k, v in ckpt["model"].items()},
                "classes": ckpt["classes"], "arch": ckpt.get("arch", "resnet18")}, dst)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--esrnet", required=True)
    ap.add_argument("--esrgan", required=True)
    ap.add_argument("--classifier", required=True)
    ap.add_argument("--out", default="export")
    ap.add_argument("--repo-id", default=None, help="Hugging Face model repo to upload to")
    ap.add_argument("--private", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    export_generator(args.esrnet, out / APP_FILES["esrnet"])
    export_generator(args.esrgan, out / APP_FILES["esrgan"])
    export_classifier(args.classifier, out / APP_FILES["classifier"])
    write_json({"files": APP_FILES, "sources": {"esrnet": args.esrnet, "esrgan": args.esrgan, "classifier": args.classifier}},
               out / "manifest.json")
    for f in sorted(out.iterdir()):
        print(f"[export] {f.name}: {f.stat().st_size / 1e6:.1f} MB")

    if args.repo_id:
        from huggingface_hub import HfApi

        token = os.environ.get("HF_TOKEN")
        if not token:
            sys.exit("Set HF_TOKEN (a write token from huggingface.co/settings/tokens) to upload.")
        api = HfApi(token=token)
        api.create_repo(args.repo_id, repo_type="model", private=args.private, exist_ok=True)
        api.upload_folder(folder_path=str(out), repo_id=args.repo_id, repo_type="model")
        print(f"[export] uploaded to https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
