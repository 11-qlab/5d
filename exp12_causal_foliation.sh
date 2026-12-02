#!/usr/bin/env bash
set -euo pipefail

ENGINE="./nx5_coupled_engine.py"
BASE_OUT="results/exp12_causal_foliation"
mkdir -p "$BASE_OUT"

# Compare weak vs strong volume stabilization and positive vs negative kappa5
CONFIGS=(
  "weak_vol_pos_k5:-0.4:0.20:0.15:0.02:0.02"
  "strong_vol_neg_k5:-0.4:0.20:0.15:-0.02:0.25"
  "symmetric_high_xi:0.5:0.20:0.80:0.00:0.10"
)

for cfg in "${CONFIGS[@]}"; do
  IFS=":" read -r name m2 lam xi k5 gamma <<< "$cfg"
  for seed in 521 2026; do
    out_dir="${BASE_OUT}/${name}_seed_${seed}"
    echo "=== Running ${name} (seed=${seed}) ==="
    python3 "$ENGINE" \
      --L 3 \
      --jitter 0.03 \
      --m2 "$m2" \
      --lam "$lam" \
      --xi "$xi" \
      --kappa5 "$k5" \
      --gamma-vol "$gamma" \
      --step 0.55 \
      --p-move25 0.5 \
      --geom-attempts 16 \
      --burnin 140 \
      --sweeps 450 \
      --measure-every 5 \
      --seed "$seed" \
      --out "$out_dir"
  done
done

echo "Experiment 12 complete. Results saved under ${BASE_OUT}/"
