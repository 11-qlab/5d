#!/usr/bin/env bash
set -euo pipefail

M2="${1:--0.5}"
LAM="${2:-0.25}"
XI="${3:-0.25}"
OUT="${4:-results/demand_custom}"

python3 ./demand_5d_probe.py \
  --L 3 \
  --jitter 0.02 \
  --m2 "$M2" \
  --lam "$LAM" \
  --xi "$XI" \
  --kappa5 0.01 \
  --gamma-vol 0.08 \
  --burnin 80 \
  --sweeps 250 \
  --measure-every 5 \
  --seed 521 \
  --out "$OUT"
