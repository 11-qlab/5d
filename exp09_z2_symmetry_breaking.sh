#!/usr/bin/env bash
set -euo pipefail

ENGINE="./nx5_coupled_engine.py"
BASE_OUT="results/exp09_z2_symmetry_breaking"
mkdir -p "$BASE_OUT"

M2_VALUES=("-2.0" "-1.2" "-0.6" "-0.2" "0.0" "0.2" "0.8")
SEEDS=("521" "1337" "2026")

for m2 in "${M2_VALUES[@]}"; do
  for seed in "${SEEDS[@]}"; do
    tag="m2_${m2}_seed_${seed}"
    out_dir="${BASE_OUT}/${tag}"
    echo "=== Running ${tag} ==="
    python3 "$ENGINE" \
      --L 3 \
      --jitter 0.02 \
      --m2 "$m2" \
      --lam 0.25 \
      --xi 0.10 \
      --kappa5 0.01 \
      --gamma-vol 0.08 \
      --step 0.6 \
      --geom-attempts 10 \
      --burnin 120 \
      --sweeps 400 \
      --measure-every 5 \
      --seed "$seed" \
      --out "$out_dir"
  done
done

echo "Experiment 09 complete. Summaries written under ${BASE_OUT}/"
