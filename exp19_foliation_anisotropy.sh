#!/usr/bin/env bash
set -euo pipefail

ENGINE="./nx5_foliation_engine.py"
BASE_OUT="results/exp19_foliation_anisotropy"
mkdir -p "$BASE_OUT"

CASES=(
  "loose_vol:-0.5:0.25:0.30:0.02:0.02"
  "tight_vol:-0.5:0.25:0.30:0.00:0.30"
)

for item in "${CASES[@]}"; do
  IFS=":" read -r label m2 lam xi k5 gamma <<< "$item"
  for seed in 521 2026; do
    out_dir="${BASE_OUT}/${label}_seed_${seed}"
    echo "=== [EXP19] ${label} seed=${seed} ==="
    python3 "$ENGINE" \
      --L 3 \
      --slices 3 \
      --jitter 0.04 \
      --m2 "$m2" \
      --lam "$lam" \
      --xi "$xi" \
      --kappa5 "$k5" \
      --gamma-vol "$gamma" \
      --geom-attempts 16 \
      --burnin 120 \
      --sweeps 400 \
      --measure-every 5 \
      --seed "$seed" \
      --out "$out_dir"
  done
done

echo "Experiment 19 complete."
