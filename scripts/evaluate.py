"""Evaluate SR models on the test split: image quality + usefulness for classification.

  python scripts/evaluate.py --data-dir data --classifier runs/c0_resnet18/best.pth \
      --models E1=runs/e1_realesrnet_B/best.pth E2=runs/e2_realesrgan_B/best.pth \
               E3=runs/e3_realesrnet_A/best.pth E4=runs/e4_realesrgan_A/best.pth \
      --official --out results

For every test degradation (A, B) it evaluates: bicubic upsampling (E0), each
model, optionally the official zero-shot checkpoints, and the HR upper bound.

Writes:
  results/summary.csv     one row per condition: PSNR, SSIM, LPIPS, accuracy, macro-F1 (+ 95% bootstrap CIs)
  results/pairwise.csv    paired comparisons: McNemar exact p (Holm-adjusted), accuracy diff CI, PSNR/LPIPS diff CI
  results/per_image.csv   every image x condition, for your own analysis
  results/samples/*.png   side-by-side visual comparisons
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from srgen.archs import build_generator  # noqa: E402
from srgen.classifier import load_classifier, predict_proba  # noqa: E402
from srgen.data import SRPairDataset  # noqa: E402
from srgen.degrade import upsample_bicubic  # noqa: E402
from srgen.metrics import (LPIPSMetric, bootstrap_diff_ci, bootstrap_mean_ci, holm_adjust,  # noqa: E402
                           mcnemar_exact, psnr_y, ssim_y)
from srgen.utils import get_device, img_to_tensor, tensor_to_img, write_json  # noqa: E402
from srgen.weights import load_official, load_state  # noqa: E402

DEFAULT_PAIRS = ["E2:E1", "E4:E3", "E1:E3", "E2:E4"]


def load_sr_model(spec: str, device: torch.device, weights_dir: str) -> torch.nn.Module:
    net = build_generator()
    if Path(spec).exists():
        load_state(net, spec)
    else:
        load_official(net, spec, weights_dir)
    return net.to(device).eval()


@torch.no_grad()
def run_condition(name: str, deg: str, loader: DataLoader, device: torch.device, classifier, lpips_fn,
                  sr_fn, sample_ids: set[str], samples: dict) -> list[dict]:
    rows = []
    for lr, hr, label, ids in loader:
        sr = sr_fn(lr).clamp(0, 1)
        probs = predict_proba(classifier, sr.to(device)).cpu()
        lp = lpips_fn(sr, hr).tolist() if (lpips_fn is not None and name != "HR") else [float("nan")] * len(ids)
        for i, img_id in enumerate(ids):
            s_img, h_img = tensor_to_img(sr[i]), tensor_to_img(hr[i])
            pred = int(probs[i].argmax())
            rows.append({
                "condition": name, "degradation": deg, "image": img_id, "label": int(label[i]), "pred": pred,
                "correct": int(pred == int(label[i])), "confidence": float(probs[i, pred]),
                "psnr": psnr_y(s_img, h_img) if name != "HR" else float("nan"),
                "ssim": ssim_y(s_img, h_img) if name != "HR" else float("nan"),
                "lpips": lp[i],
            })
            if img_id in sample_ids:
                tiles = samples.setdefault((deg, img_id), {})
                tiles[name] = s_img
                tiles["_lr"] = tensor_to_img(lr[i])
                tiles["HR"] = h_img
    return rows


def summarise(rows: list[dict], n_classes: int) -> dict:
    y = np.array([r["label"] for r in rows])
    p = np.array([r["pred"] for r in rows])
    correct = np.array([r["correct"] for r in rows])
    out = {"n": len(rows), "accuracy": float(correct.mean()), "macro_f1": float(f1_score(y, p, average="macro", labels=list(range(n_classes))))}
    out["acc_ci_low"], out["acc_ci_high"] = bootstrap_mean_ci(correct)
    for m in ("psnr", "ssim", "lpips"):
        v = np.array([r[m] for r in rows], float)
        if np.all(np.isnan(v)):
            out[m] = out[f"{m}_ci_low"] = out[f"{m}_ci_high"] = float("nan")
        else:
            out[m] = float(np.nanmean(v))
            out[f"{m}_ci_low"], out[f"{m}_ci_high"] = bootstrap_mean_ci(v[~np.isnan(v)])
    return out


def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def save_sample_grid(deg: str, img_id: str, tiles: dict[str, np.ndarray], order: list[str], out: Path) -> None:
    size, pad, label_h = 256, 8, 28
    names = ["LR (nearest)"] + [n for n in order if n in tiles]
    imgs = [np.asarray(Image.fromarray(tiles["_lr"]).resize((size, size), Image.Resampling.NEAREST))] + [tiles[n] for n in names[1:]]
    canvas = Image.new("RGB", (len(imgs) * (size + pad) + pad, size + label_h + 2 * pad), (240, 235, 222))
    draw = ImageDraw.Draw(canvas)
    for i, (name, im) in enumerate(zip(names, imgs)):
        x = pad + i * (size + pad)
        canvas.paste(Image.fromarray(im), (x, pad + label_h))
        draw.text((x, pad + 6), name, fill=(31, 43, 224))
    out.mkdir(parents=True, exist_ok=True)
    canvas.save(out / f"{deg}_{img_id.replace('/', '_')}.png")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--classifier", required=True)
    ap.add_argument("--models", nargs="*", default=[], help="NAME=checkpoint pairs, e.g. E1=runs/e1_realesrnet_B/best.pth")
    ap.add_argument("--official", action="store_true", help="Also evaluate the official checkpoints zero-shot")
    ap.add_argument("--degradations", nargs="+", default=["A", "B"])
    ap.add_argument("--pairs", nargs="*", default=None, help=f"Pairwise tests NAME:NAME (default {DEFAULT_PAIRS} when present)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--samples", type=int, default=6, help="Visual comparison grids per degradation")
    ap.add_argument("--weights-dir", default="weights")
    ap.add_argument("--no-lpips", action="store_true")
    ap.add_argument("--lpips-random-backbone", action="store_true", help="Offline testing only")
    ap.add_argument("--limit", type=int, default=None, help="Use only the first N test images (debugging)")
    args = ap.parse_args()

    device = get_device()
    out = Path(args.out)
    classifier, classes = load_classifier(args.classifier, device)
    lpips_fn = None if args.no_lpips else LPIPSMetric(device, pretrained_backbone=not args.lpips_random_backbone)

    models: dict[str, torch.nn.Module] = {}
    for spec in args.models:
        name, _, path = spec.partition("=")
        if not path:
            sys.exit(f"--models entry '{spec}' must be NAME=path")
        models[name] = load_sr_model(path, device, args.weights_dir)
    if args.official:
        models["official_RealESRNet"] = load_sr_model("RealESRNet_x4plus", device, args.weights_dir)
        models["official_RealESRGAN"] = load_sr_model("RealESRGAN_x4plus", device, args.weights_dir)

    def bicubic_fn(lr: torch.Tensor) -> torch.Tensor:
        return torch.stack([img_to_tensor(upsample_bicubic(tensor_to_img(x))) for x in lr])

    def model_fn(net):
        return lambda lr: net(lr.to(device)).float().cpu()

    order = ["bicubic", *models.keys(), "HR"]
    all_rows: list[dict] = []
    samples: dict = {}
    for deg in args.degradations:
        ds = SRPairDataset(args.data_dir, deg, "test", limit=args.limit)
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=2)
        step = max(1, len(ds) // max(args.samples, 1))
        sample_ids = {f"{c}/{n}" for c, n in ds.items[::step][: args.samples]} if args.samples else set()
        conditions = [("bicubic", bicubic_fn)] + [(n, model_fn(m)) for n, m in models.items()]
        for name, fn in conditions:
            print(f"[eval] degradation {deg} | {name}")
            all_rows += run_condition(name, deg, loader, device, classifier, lpips_fn, fn, sample_ids, samples)
        if deg == args.degradations[0]:  # HR upper bound is independent of the degradation
            print("[eval] HR upper bound")
            hr_rows = []
            for _, hr, label, ids in loader:
                probs = predict_proba(classifier, hr.to(device)).cpu()
                for i, img_id in enumerate(ids):
                    pred = int(probs[i].argmax())
                    hr_rows.append({"condition": "HR", "degradation": "-", "image": img_id, "label": int(label[i]),
                                    "pred": pred, "correct": int(pred == int(label[i])), "confidence": float(probs[i, pred]),
                                    "psnr": float("nan"), "ssim": float("nan"), "lpips": float("nan")})
            all_rows += hr_rows

    # ---------------- summary
    summary = []
    groups: dict[tuple[str, str], list[dict]] = {}
    for r in all_rows:
        groups.setdefault((r["condition"], r["degradation"]), []).append(r)
    for (cond, deg), rows in groups.items():
        summary.append({"condition": cond, "test_degradation": deg, **summarise(rows, len(classes))})
    write_csv(summary, out / "summary.csv")
    write_csv([{**r, "label_name": classes[r["label"]], "pred_name": classes[r["pred"]]} for r in all_rows], out / "per_image.csv")

    # ---------------- pairwise tests
    names = set(models)
    pairs = args.pairs if args.pairs is not None else [p for p in DEFAULT_PAIRS if set(p.split(":")) <= names]
    pairs = [*pairs, *[f"{m}:bicubic" for m in models]]
    pair_rows = []
    for deg in args.degradations:
        for pair in pairs:
            a, b = pair.split(":")
            ra = sorted(groups.get((a, deg), []), key=lambda r: r["image"])
            rb = sorted(groups.get((b, deg), []), key=lambda r: r["image"])
            if not ra or not rb:
                continue
            ca = np.array([r["correct"] for r in ra])
            cb = np.array([r["correct"] for r in rb])
            mc = mcnemar_exact(ca, cb)
            diff, lo, hi = bootstrap_diff_ci(ca, cb)
            row = {"test_degradation": deg, "a": a, "b": b, "acc_a": ca.mean(), "acc_b": cb.mean(),
                   "acc_diff": diff, "acc_diff_ci_low": lo, "acc_diff_ci_high": hi, **mc}
            for m in ("psnr", "lpips"):
                va = np.array([r[m] for r in ra], float)
                vb = np.array([r[m] for r in rb], float)
                if not (np.all(np.isnan(va)) or np.all(np.isnan(vb))):
                    d = va - vb
                    row[f"{m}_diff"] = float(np.nanmean(d))
                    row[f"{m}_diff_ci_low"], row[f"{m}_diff_ci_high"] = bootstrap_mean_ci(d[~np.isnan(d)])
            pair_rows.append(row)
    if pair_rows:
        adj = holm_adjust([r["p_value"] for r in pair_rows])
        keys = sorted({k for r in pair_rows for k in r})
        for r, p in zip(pair_rows, adj):
            r["p_holm"] = p
            for k in keys:
                r.setdefault(k, float("nan"))
        write_csv(pair_rows, out / "pairwise.csv")

    for (deg, img_id), tiles in samples.items():
        save_sample_grid(deg, img_id, tiles, order, out / "samples")
    write_json({"classes": classes, "models": {k: v for k, v in (s.split("=") for s in args.models)},
                "official": args.official, "degradations": args.degradations, "pairs": pairs}, out / "run_info.json")

    print("\n[eval] summary")
    for s in summary:
        print(f"  {s['condition']:<22} {s['test_degradation']:<2} acc={s['accuracy']:.4f} "
              f"[{s['acc_ci_low']:.3f},{s['acc_ci_high']:.3f}] f1={s['macro_f1']:.4f} "
              f"psnr={s['psnr']:.2f} ssim={s['ssim']:.4f} lpips={s['lpips']:.4f}")
    print(f"[eval] wrote {out}/summary.csv, pairwise.csv, per_image.csv, samples/")


if __name__ == "__main__":
    main()
