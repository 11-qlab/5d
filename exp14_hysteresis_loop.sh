#!/usr/bin/env bash
set -euo pipefail

ENGINE="./nx5_coupled_engine.py"
BASE_OUT="results/exp14_hysteresis_loop"
mkdir -p "$BASE_OUT"

FORWARD_M2=("0.8" "0.2" "-0.2" "-0.6" "-1.0" "-1.4" "-1.8")
REVERSE_M2=("-1.8" "-1.4" "-1.0" "-0.6" "-0.2" "0.2" "0.8")

step_idx=0
for m2 in "${FORWARD_M2[@]}"; do
  step_idx=$((step_idx + 1))
  out_dir="${BASE_OUT}/fwd_$(printf "%02d" "$step_idx")_m2_${m2}"
  echo "=== [FWD ${step_idx}] m2=${m2} ==="
  python3 "$ENGINE" \
    --L 3 \
    --jitter 0.02 \
    --m2 "$m2" \
    --lam 0.30 \
    --xi 0.25 \
    --kappa5 0.01 \
    --gamma-vol 0.10 \
    --step 0.55 \
    --geom-attempts 14 \
    --burnin 100 \
    --sweeps 300 \
    --measure-every 5 \
    --seed 521 \
    --out "$out_dir"
done

step_idx=0
for m2 in "${REVERSE_M2[@]}"; do
  step_idx=$((step_idx + 1))
  out_dir="${BASE_OUT}/rev_$(printf "%02d" "$step_idx")_m2_${m2}"
  echo "=== [REV ${step_idx}] m2=${m2} ==="
  python3 "$ENGINE" \
    --L 3 \
    --jitter 0.02 \
    --m2 "$m2" \
    --lam 0.30 \
    --xi 0.25 \
    --kappa5 0.01 \
    --gamma-vol 0.10 \
    --step 0.55 \
    --geom-attempts 14 \
    --burnin 100 \
    --sweeps 300 \
    --measure-every 5 \
    --seed 521 \
    --out "$out_dir"
done

echo "Experiment 14 complete. Compare fwd_* vs rev_* summaries under ${BASE_OUT}/"
