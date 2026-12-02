#!/usr/bin/env bash
set -euo pipefail

cd /root/projects/5d

python3 -u src/nx5_scalar_fem.py \
  --L 3 \
  --m2 0.5 \
  --lam 0.1 \
  --burnin 1 \
  --sweeps 1 \
  --measure-every 1 \
  --seed 521 \
  --out results/exp04_spectral
