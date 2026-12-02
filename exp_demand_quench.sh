#!/usr/bin/env bash
set -euo pipefail

PROBE="./demand_5d_probe.py"
BASE_OUT="results/demand_quench"
mkdir -p "$BASE_OUT"

for start_type in "hot_0.05" "cold_1.50"; do
  std_val="${start_type#*_}"
  out_dir="${BASE_OUT}/${start_type}"
  echo "=== Quench probe: ${start_type} ==="
  python3 "$PROBE" \
    --L 3 \
    --jitter 0.02 \
    --init-phi-std "$std_val" \
    --m2 -0.7 \
    --lam 0.25 \
    --xi 0.30 \
    --kappa5 0.01 \
    --gamma-vol 0.08 \
    --burnin 60 \
    --sweeps 250 \
    --measure-every 5 \
    --seed 521 \
    --out "$out_dir"
done

echo "Demand quench experiment complete."
