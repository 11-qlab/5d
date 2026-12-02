#!/usr/bin/env bash
set -euo pipefail

ENGINE="./nx5_coupled_engine.py"
BASE_OUT="results/exp10_backreaction_scan"
mkdir -p "$BASE_OUT"

XI_VALUES=("-0.5" "0.0" "0.5" "1.0")
KAPPA5_VALUES=("-0.02" "0.0" "0.03")

for xi in "${XI_VALUES[@]}"; do
  for k5 in "${KAPPA5_VALUES[@]}"; do
    tag="xi_${xi}_kappa5_${k5}"
    out_dir="${BASE_OUT}/${tag}"
    echo "=== Running ${tag} ==="
    python3 "$ENGINE" \
      --L 3 \
      --jitter 0.02 \
      --m2 -0.5 \
      --lam 0.20 \
      --xi "$xi" \
      --kappa5 "$k5" \
      --gamma-vol 0.10 \
      --step 0.5 \
      --geom-attempts 14 \
      --burnin 120 \
      --sweeps 350 \
      --measure-every 5 \
      --seed 521 \
      --out "$out_dir"
  done
done

echo "Experiment 10 complete. Summaries written under ${BASE_OUT}/"
