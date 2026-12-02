#!/usr/bin/env bash
set -euo pipefail

./exp14_hysteresis_loop.sh
./exp15_strong_xi_boundary.sh

python3 ./analyze_effective_ds.py \
  --L 3 \
  --jitter 0.02 \
  --m2 -0.8 \
  --lam 0.25 \
  --xi 0.25 \
  --phi-rms 0.75 \
  --seed 521 \
  --out results/exp16_effective_ds

./exp17_finite_size_scaling.sh
./exp18_volume_target_scan.sh

python3 ./analyze_ensembles.py \
  --root results \
  --out-json results/ensemble_report.json \
  --out-csv results/ensemble_report.csv

echo "Complete 5D experiment suite finished."
