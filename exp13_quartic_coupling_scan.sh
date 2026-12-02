#!/usr/bin/env bash
set -euo pipefail

ENGINE="./nx5_coupled_engine.py"
BASE_OUT="results/exp13_quartic_scan"
mkdir -p "$BASE_OUT"

LAM_VALUES=("0.01" "0.05" "0.25" "1.0" "2.5")
SEEDS=("521" "1337" "2026")

for lam in "${LAM_VALUES[@]}"; do
  for seed in "${SEEDS[@]}"; do
    out_dir="${BASE_OUT}/lam_${lam}_seed_${seed}"
    echo "=== Running lam=${lam} seed=${seed} ==="
    python3 "$ENGINE" \
      --L 3 \
      --jitter 0.02 \
      --m2 -0.6 \
      --lam "$lam" \
      --xi 0.15 \
      --kappa5 0.01 \
      --gamma-vol 0.08 \
      --step 0.6 \
      --geom-attempts 12 \
      --burnin 120 \
      --sweeps 400 \
      --measure-every 5 \
      --seed "$seed" \
      --out "$out_dir"
  done
done

echo "Experiment 13 complete. Results saved under ${BASE_OUT}/"
