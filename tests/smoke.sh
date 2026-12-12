#!/usr/bin/env bash
# End-to-end smoke test on CPU with synthetic data: every script runs, nothing is meaningful.
# Needs the official weights (downloaded from GitHub on first run) but no VGG/ResNet/AlexNet ImageNet weights.
set -euo pipefail
cd "$(dirname "$0")/.."
W=${SMOKE_DIR:-/tmp/srgen-smoke}
rm -rf "$W" && mkdir -p "$W"
python tests/make_synthetic.py "$W/raw"
python scripts/prepare_data.py --src "$W/raw" --out "$W/data"
COMMON="data_dir=$W/data out_dir=$W/runs weights_dir=weights train.total_iters=2 train.batch_size=2 train.patch_size=128 \
train.num_workers=0 train.print_every=1 train.save_every=2 val.every=2 val.limit=2 val.batch_size=2 \
loss.vgg_pretrained=false val.lpips_pretrained=false"
for cfg in e1_realesrnet_B e2_realesrgan_B; do
  python scripts/train_sr.py --config configs/$cfg.yaml --set $COMMON
done
python scripts/train_classifier.py --data-dir "$W/data" --out "$W/runs/c0" --epochs 1 --batch-size 8 --num-workers 0 --no-pretrained
python scripts/evaluate.py --data-dir "$W/data" --classifier "$W/runs/c0/best.pth" \
  --models E1="$W/runs/e1_realesrnet_B/best.pth" E2="$W/runs/e2_realesrgan_B/best.pth" \
  --out "$W/results" --lpips-random-backbone --samples 1 --batch-size 4
python scripts/export_for_app.py --esrnet "$W/runs/e1_realesrnet_B/best.pth" --esrgan "$W/runs/e2_realesrgan_B/best.pth" \
  --classifier "$W/runs/c0/best.pth" --out "$W/export"
echo "SMOKE TEST PASSED -> $W"
