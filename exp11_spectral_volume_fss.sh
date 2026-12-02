#!/usr/bin/env bash
set -euo pipefail

ENGINE="./nx5_coupled_engine.py"
BASE_OUT="results/exp11_spectral_comparison"
mkdir -p "$BASE_OUT"

for mode in "coupled_broken" "coupled_symmetric"; do
  if [ "$mode" = "coupled_broken" ]; then
    m2="-0.8"
    xi="0.25"
    k5="0.01"
  else
    m2="0.6"
    xi="0.0"
    k5="0.0"
  fi

  out_dir="${BASE_OUT}/${mode}"
  echo "=== Running ${mode} ==="
  python3 "$ENGINE" \
    --L 3 \
    --jitter 0.02 \
    --m2 "$m2" \
    --lam 0.25 \
    --xi "$xi" \
    --kappa5 "$k5" \
    --gamma-vol 0.08 \
    --step 0.5 \
    --geom-attempts 15 \
    --burnin 150 \
    --sweeps 300 \
    --measure-every 5 \
    --seed 521 \
    --out "$out_dir"
done

echo "Experiment 11 complete. Compare spectral_dimension_init.csv vs spectral_dimension_final.csv"
