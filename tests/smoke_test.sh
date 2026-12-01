#!/usr/bin/env bash
# End-to-end check of every script on a tiny synthetic dataset (CPU, ~1-2 minutes).
# Run from the repository root:  bash tests/smoke_test.sh
set -euo pipefail
S=smoke
rm -rf "$S"
python tests/make_synthetic_data.py --out $S/LEVIR-CD --size 512 --n 3
python scripts/prepare_data.py --src $S/LEVIR-CD --dst $S/levir256 --size 256
python scripts/baseline_diff.py --data $S/levir256 --out $S/results/baseline
python scripts/train.py --data $S/levir256 --out $S/checkpoints/unet --epochs 2 --batch-size 4 --base 8 --workers 0
python scripts/train.py --data $S/levir256 --out $S/checkpoints/unet_aug --epochs 2 --batch-size 4 --base 8 --workers 0 --quality-aug
python scripts/evaluate.py --data $S/levir256 --baseline $S/results/baseline/baseline.json \
  --unet $S/checkpoints/unet/best.pt --unet-aug $S/checkpoints/unet_aug/best.pt \
  --out $S/results/metrics.csv --workers 0
python scripts/make_report.py --metrics $S/results/metrics.csv --checkpoints $S/checkpoints --paper $S/paper
python scripts/visualize.py --data $S/levir256 --baseline $S/results/baseline/baseline.json \
  --unet $S/checkpoints/unet/best.pt --unet-aug $S/checkpoints/unet_aug/best.pt \
  --n 3 --out $S/paper/figures/qualitative.png
echo "Smoke test passed."
