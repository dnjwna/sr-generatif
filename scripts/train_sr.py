"""Fine-tune Real-ESRNet (L1) or Real-ESRGAN (L1 + perceptual + GAN) on UC Merced.

  python scripts/train_sr.py --config configs/e2_realesrgan_B.yaml
  python scripts/train_sr.py --config configs/e2_realesrgan_B.yaml --benchmark 30   # time it, no saving
  python scripts/train_sr.py --config ... --set train.total_iters=4000              # override any key

Resumes automatically from <out_dir>/latest.pth, so a run can span several
Kaggle sessions. The best checkpoint on the validation set is <out_dir>/best.pth
(selected by PSNR for Real-ESRNet and by LPIPS for Real-ESRGAN).
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from srgen.archs import build_discriminator, build_generator  # noqa: E402
from srgen.data import SRPairDataset, SRTrainDataset  # noqa: E402
from srgen.losses import PerceptualLoss, gan_loss  # noqa: E402
from srgen.metrics import LPIPSMetric, psnr_y, ssim_y  # noqa: E402
from srgen.utils import (CSVLogger, ModelEMA, Timer, atomic_torch_save, get_device,  # noqa: E402
                         load_config, seed_everything, tensor_to_img, unwrap, write_json)
from srgen.weights import load_official, load_state  # noqa: E402


def init_weights(model: nn.Module, spec: str | None, weights_dir: str) -> None:
    if not spec:
        print("[train] WARNING: training from random init")
        return
    if Path(spec).exists():
        load_state(model, spec)
    else:
        load_official(model, spec, weights_dir)
    print(f"[train] initialised from {spec}")


@torch.no_grad()
def validate(model: nn.Module, loader: DataLoader, device: torch.device, lpips_fn: LPIPSMetric | None) -> dict[str, float]:
    model.eval()
    psnrs, ssims, lp = [], [], []
    for lr, hr, _, _ in loader:
        sr = model(lr.to(device)).float().clamp(0, 1)
        for s, h in zip(sr, hr):
            s_img, h_img = tensor_to_img(s), tensor_to_img(h)
            psnrs.append(psnr_y(s_img, h_img))
            ssims.append(ssim_y(s_img, h_img))
        if lpips_fn is not None:
            lp.extend(lpips_fn(sr, hr).tolist())
    out = {"psnr": float(np.mean(psnrs)), "ssim": float(np.mean(ssims))}
    if lp:
        out["lpips"] = float(np.mean(lp))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[], help="Overrides, e.g. train.total_iters=2000")
    ap.add_argument("--benchmark", type=int, default=0, help="Run N iterations, report speed, save nothing")
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    tcfg, lcfg, vcfg = cfg["train"], cfg["loss"], cfg["val"]
    seed_everything(cfg.get("seed", 2026))
    device = get_device(cfg.get("device"))
    out_dir = Path(cfg["out_dir"]) / cfg["name"]
    use_gan = lcfg.get("gan_weight", 0) > 0
    use_percep = lcfg.get("perceptual_weight", 0) > 0
    amp = bool(tcfg.get("amp", True)) and device.type == "cuda"
    print(f"[train] {cfg['name']} | degradation {cfg['degradation']} | GAN={use_gan} | device {device} | amp={amp}")

    # ---------------- data
    train_set = SRTrainDataset(cfg["data_dir"], cfg["degradation"], patch_size=tcfg.get("patch_size", 256))
    gen = torch.Generator().manual_seed(cfg.get("seed", 2026))
    train_loader = DataLoader(train_set, batch_size=tcfg["batch_size"], shuffle=True, drop_last=True,
                              num_workers=tcfg.get("num_workers", 2), pin_memory=device.type == "cuda",
                              persistent_workers=tcfg.get("num_workers", 2) > 0, generator=gen)
    val_set = SRPairDataset(cfg["data_dir"], cfg["degradation"], "val", limit=vcfg.get("limit"))
    val_loader = DataLoader(val_set, batch_size=vcfg.get("batch_size", 8), shuffle=False, num_workers=1)

    # ---------------- models
    weights_dir = cfg.get("weights_dir", "weights")
    net_g = build_generator()
    init_weights(net_g, cfg.get("init_g"), weights_dir)
    net_g.to(device)
    net_d = None
    if use_gan:
        net_d = build_discriminator()
        init_weights(net_d, cfg.get("init_d"), weights_dir)
        net_d.to(device)
    if tcfg.get("multi_gpu", True) and torch.cuda.device_count() > 1:
        print(f"[train] DataParallel over {torch.cuda.device_count()} GPUs")
        net_g = nn.DataParallel(net_g)
        if net_d is not None:
            net_d = nn.DataParallel(net_d)
    ema = ModelEMA(net_g, decay=tcfg.get("ema_decay", 0.999))

    percep = PerceptualLoss(lcfg.get("perceptual_layers"), pretrained=lcfg.get("vgg_pretrained", True)).to(device) if use_percep else None

    betas = tuple(tcfg.get("betas", (0.9, 0.99)))
    opt_g = torch.optim.Adam(net_g.parameters(), lr=tcfg["lr_g"], betas=betas)
    opt_d = torch.optim.Adam(net_d.parameters(), lr=tcfg["lr_d"], betas=betas) if use_gan else None
    total = int(tcfg["total_iters"])
    milestones = [int(m * total) if m < 1 else int(m) for m in tcfg.get("milestones", [0.5, 0.75])]
    sched_g = torch.optim.lr_scheduler.MultiStepLR(opt_g, milestones, gamma=tcfg.get("gamma", 0.5))
    sched_d = torch.optim.lr_scheduler.MultiStepLR(opt_d, milestones, gamma=tcfg.get("gamma", 0.5)) if use_gan else None
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    # ---------------- resume
    start_iter, best = 0, None
    select_metric = vcfg.get("select_metric", "lpips" if use_gan else "psnr")
    higher_better = select_metric in ("psnr", "ssim")
    latest = out_dir / "latest.pth"
    if latest.exists() and not args.benchmark:
        ck = torch.load(latest, map_location="cpu", weights_only=False)
        unwrap(net_g).load_state_dict(ck["net_g"])
        ema.ema.load_state_dict(ck["net_g_ema"])
        opt_g.load_state_dict(ck["opt_g"])
        sched_g.load_state_dict(ck["sched_g"])
        scaler.load_state_dict(ck["scaler"])
        if use_gan:
            unwrap(net_d).load_state_dict(ck["net_d"])
            opt_d.load_state_dict(ck["opt_d"])
            sched_d.load_state_dict(ck["sched_d"])
        start_iter, best = ck["iter"], ck.get("best")
        torch.set_rng_state(ck["torch_rng"])
        print(f"[train] resumed from iter {start_iter} (best {select_metric}={best})")
    ema.ema.to(device)

    need_lpips = select_metric == "lpips" or vcfg.get("compute_lpips", use_gan)
    lpips_fn = LPIPSMetric(device, pretrained_backbone=vcfg.get("lpips_pretrained", True)) if need_lpips else None

    if not args.benchmark:
        out_dir.mkdir(parents=True, exist_ok=True)
        write_json(cfg, out_dir / "config.json")
    log = CSVLogger(out_dir / "train_log.csv", ["iter", "l_pix", "l_percep", "l_g_gan", "l_d_real", "l_d_fake", "lr_g", "sec_per_iter"]) if not args.benchmark else None
    vlog = CSVLogger(out_dir / "val_log.csv", ["iter", "psnr", "ssim", "lpips", "is_best"]) if not args.benchmark else None

    def save(path: Path, it: int) -> None:
        state = {"iter": it, "best": best, "config": cfg, "net_g": unwrap(net_g).state_dict(),
                 "net_g_ema": ema.ema.state_dict(), "opt_g": opt_g.state_dict(), "sched_g": sched_g.state_dict(),
                 "scaler": scaler.state_dict(), "torch_rng": torch.get_rng_state()}
        if use_gan:
            state.update(net_d=unwrap(net_d).state_dict(), opt_d=opt_d.state_dict(), sched_d=sched_d.state_dict())
        atomic_torch_save(state, path)

    # ---------------- loop
    it = start_iter
    end_iter = start_iter + args.benchmark if args.benchmark else total
    running = {k: 0.0 for k in ("l_pix", "l_percep", "l_g_gan", "l_d_real", "l_d_fake")}
    seen = 0
    last_spi = float("nan")
    timer = Timer()
    w_pix, w_per, w_gan = lcfg.get("pixel_weight", 1.0), lcfg.get("perceptual_weight", 0.0), lcfg.get("gan_weight", 0.0)
    print_every, val_every, save_every = tcfg.get("print_every", 100), vcfg.get("every", 1000), tcfg.get("save_every", 500)
    if args.benchmark:  # report the last third so start-up cost is excluded
        print_every = max(1, args.benchmark // 3)

    while it < end_iter:
        for lr, hr in train_loader:
            if it >= end_iter:
                break
            net_g.train()
            lr = lr.to(device, non_blocking=True)
            hr = hr.to(device, non_blocking=True)

            # ---- generator step
            if use_gan:
                for p in net_d.parameters():
                    p.requires_grad_(False)
            opt_g.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                sr = net_g(lr)
                l_pix = F.l1_loss(sr, hr) * w_pix
                l_total = l_pix
                l_per = torch.zeros((), device=device)
                if use_percep:
                    l_per = percep(sr, hr) * w_per
                    l_total = l_total + l_per
            l_g_gan = torch.zeros((), device=device)
            if use_gan:
                # The spectral-norm discriminator runs in fp32 for numerical stability.
                l_g_gan = gan_loss(net_d(sr.float()), True) * w_gan
                l_total = l_total + l_g_gan
            scaler.scale(l_total).backward()
            scaler.step(opt_g)
            scaler.update()

            # ---- discriminator step
            l_d_real = l_d_fake = torch.zeros((), device=device)
            if use_gan:
                for p in net_d.parameters():
                    p.requires_grad_(True)
                opt_d.zero_grad(set_to_none=True)
                l_d_real = gan_loss(net_d(hr), True)
                l_d_real.backward()
                l_d_fake = gan_loss(net_d(sr.detach().float()), False)
                l_d_fake.backward()
                opt_d.step()
                sched_d.step()

            sched_g.step()
            ema.update(net_g)
            it += 1
            seen += 1

            for k, v in (("l_pix", l_pix), ("l_percep", l_per), ("l_g_gan", l_g_gan), ("l_d_real", l_d_real), ("l_d_fake", l_d_fake)):
                running[k] += float(v.detach())
            if not math.isfinite(float(l_total.detach())):
                raise FloatingPointError(f"Non-finite loss at iter {it}; lower lr or disable amp")

            if it % print_every == 0 or it == end_iter:
                spi = timer.elapsed() / seen
                last_spi = spi
                avg = {k: v / seen for k, v in running.items()}
                print(f"[train] it {it}/{total} | " + " ".join(f"{k}={v:.4f}" for k, v in avg.items()) + f" | {spi:.2f}s/it")
                if log:
                    log.log({"iter": it, **avg, "lr_g": opt_g.param_groups[0]["lr"], "sec_per_iter": spi})
                running = {k: 0.0 for k in running}
                seen = 0
                timer = Timer()

            if args.benchmark:
                continue
            if it % val_every == 0 or it == total:
                metrics = validate(ema.ema, val_loader, device, lpips_fn)
                score = metrics.get(select_metric)
                is_best = best is None or (score > best if higher_better else score < best)
                if is_best:
                    best = score
                    atomic_torch_save({"iter": it, "metrics": metrics, "config": cfg, "net_g_ema": ema.ema.state_dict()}, out_dir / "best.pth")
                print(f"[val] it {it} | " + " ".join(f"{k}={v:.4f}" for k, v in metrics.items()) + (" | best" if is_best else ""))
                vlog.log({"iter": it, **metrics, "is_best": int(is_best)})
            if it % save_every == 0 or it == total:
                save(latest, it)

    if args.benchmark:
        spi = last_spi
        print(f"[benchmark] ~{spi:.3f} s/iter (last window). total_iters={total} -> ~{spi * total / 3600:.1f} h "
              f"(+ validation every {val_every} iters)")
        return
    write_json({"best_" + select_metric: best, "iters": it}, out_dir / "summary.json")
    print(f"[train] done. best {select_metric}={best} -> {out_dir / 'best.pth'}")


if __name__ == "__main__":
    main()
