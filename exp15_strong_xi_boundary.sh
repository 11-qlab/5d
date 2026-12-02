#!/usr/bin/env bash
set -euo pipefail

ENGINE="./nx5_coupled_engine.py"
BASE_OUT="results/exp15_strong_xi_boundary"
mkdir -p "$BASE_OUT"

XI_EXTREMES=("-2.0" "-1.0" "1.5" "3.0")
SEEDS=("521" "2026")

for xi in "${XI_EXTREMES[@]}"; do
  for seed in "${SEEDS[@]}"; do
    out_dir="${BASE_OUT}/xi_${xi}_seed_${seed}"
    echo "=== Running strong xi=${xi} seed=${seed} ==="
    python3 "$ENGINE" \
      --L 3 \
      --jitter 0.03 \
      --m2 -0.5 \
      --lam 0.25 \
      --xi "$xi" \
      --kappa5 0.0 \
      --gamma-vol 0.02 \
      --step 0.5 \
      --geom-attempts 16 \
      --burnin 120 \
      --sweeps 350 \
      --measure-every 5 \
      --seed "$seed" \
      --out "$out_dir"
  done
done

echo "Experiment 15 complete. Results under ${BASE_OUT}/"
