"""Train the land-use classifier (C0) on HR images only, then freeze it.

  python scripts/train_classifier.py --data-dir data --out runs/c0_resnet18

The classifier never sees LR or SR images during training, so evaluate.py can
measure how useful each SR output is as input to a fixed HR-trained model.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from srgen.classifier import build_classifier, normalize  # noqa: E402
from srgen.data import ClassifyDataset, SplitInfo  # noqa: E402
from srgen.utils import CSVLogger, atomic_torch_save, get_device, seed_everything, write_json  # noqa: E402


class GeometricAugment:
    """Flips and 90-degree rotations: valid for nadir aerial imagery, no resolution change."""

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if torch.rand(()) < 0.5:
            x = x.flip(-1)
        if torch.rand(()) < 0.5:
            x = x.flip(-2)
        return torch.rot90(x, int(torch.randint(0, 4, ())), dims=(-2, -1))


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = total = 0
    for x, y in loader:
        logits = model(normalize(x.to(device)))
        correct += int((logits.argmax(1).cpu() == y).sum())
        total += len(y)
    return correct / max(total, 1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out", default="runs/c0_resnet18")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--no-pretrained", action="store_true", help="Random init (offline testing only)")
    args = ap.parse_args()

    seed_everything(args.seed)
    device = get_device()
    info = SplitInfo(args.data_dir)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    train_set = ClassifyDataset(args.data_dir, "train", transform=GeometricAugment())
    val_set = ClassifyDataset(args.data_dir, "val")
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
                              drop_last=False, generator=torch.Generator().manual_seed(args.seed))
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    model = build_classifier(len(info.classes), pretrained=not args.no_pretrained).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * len(train_loader))
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)
    log = CSVLogger(out / "log.csv", ["epoch", "train_loss", "train_acc", "val_acc"])

    best = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses, correct, total = [], 0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            logits = model(normalize(x))
            loss = crit(logits, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            losses.append(loss.item())
            correct += int((logits.argmax(1) == y).sum())
            total += len(y)
        val_acc = evaluate(model, val_loader, device)
        train_acc = correct / total
        log.log({"epoch": epoch, "train_loss": float(np.mean(losses)), "train_acc": train_acc, "val_acc": val_acc})
        flag = ""
        if val_acc > best:
            best = val_acc
            atomic_torch_save({"model": model.state_dict(), "classes": info.classes, "arch": "resnet18",
                               "epoch": epoch, "val_acc": val_acc}, out / "best.pth")
            flag = " | best"
        print(f"[cls] epoch {epoch}/{args.epochs} loss={np.mean(losses):.4f} train_acc={train_acc:.4f} val_acc={val_acc:.4f}{flag}")

    write_json({"best_val_acc": best, "epochs": args.epochs, "classes": info.classes}, out / "summary.json")
    print(f"[cls] done. best val_acc={best:.4f} -> {out / 'best.pth'}")


if __name__ == "__main__":
    main()
