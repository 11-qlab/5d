#!/usr/bin/env bash
set -euo pipefail

ENGINE="./nx5_defect_engine.py"
BASE_OUT="results/exp20_defect_backreaction"
mkdir -p "$BASE_OUT"

PINS=("0.0" "0.5" "1.2" "2.0")
XIS=("-0.5" "0.0" "0.6")

for pin in "${PINS[@]}"; do
  for xi in "${XIS[@]}"; do
    out_dir="${BASE_OUT}/pin_${pin}_xi_${xi}"
    echo "=== [EXP20] pin=${pin} xi=${xi} ==="
    python3 "$ENGINE" \
      --L 3 \
      --jitter 0.02 \
      --pin-strength "$pin" \
      --pin-width 0.85 \
      --m2 -0.5 \
      --lam 0.25 \
      --xi "$xi" \
      --kappa5 0.01 \
      --gamma-vol 0.08 \
      --geom-attempts 14 \
      --burnin 120 \
      --sweeps 350 \
      --measure-every 5 \
      --seed 521 \
      --out "$out_dir"
  done
done

echo "Experiment 20 complete."
