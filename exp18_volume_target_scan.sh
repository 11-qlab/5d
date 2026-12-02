#!/usr/bin/env bash
set -euo pipefail

ENGINE="./nx5_coupled_engine.py"
BASE_OUT="results/exp18_volume_target_scan"
mkdir -p "$BASE_OUT"

TARGETS=("29140" "29160" "29180")

for tgt in "${TARGETS[@]}"; do
  out_dir="${BASE_OUT}/n5_target_${tgt}"
  echo "=== Running n5-target=${tgt} ==="
  python3 "$ENGINE" \
    --L 3 \
    --jitter 0.02 \
    --m2 -0.5 \
    --lam 0.25 \
    --xi 0.20 \
    --kappa5 0.0 \
    --gamma-vol 0.15 \
    --n5-target "$tgt" \
    --step 0.55 \
    --geom-attempts 14 \
    --burnin 100 \
    --sweeps 300 \
    --measure-every 5 \
    --seed 521 \
    --out "$out_dir"
done

echo "Experiment 18 complete. Results under ${BASE_OUT}/"
