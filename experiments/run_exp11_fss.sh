#!/usr/bin/env bash
set -euo pipefail
cd /root/projects/5d
mkdir -p results/exp11_fss

for L in 2 3 4; do
  for m2 in 0.0 0.1 0.2 0.3 0.4 0.5 0.6; do
    for seed in 521 522 523 524; do
      tag="L${L}_m2_${m2}_s${seed}"
      echo "== exp11 $tag =="
      python3 -u src/nx5_scalar_fem.py \
        --L "$L" --m2 "$m2" --lam 0.1 \
        --burnin 300 --sweeps 2000 --measure-every 5 \
        --seed "$seed" \
        --out "results/exp11_fss/$tag"
    done
  done
done

python3 -u src/exp11_fss.py \
  --root results/exp11_fss \
  --out  results/exp11_fss
