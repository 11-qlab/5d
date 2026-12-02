#!/usr/bin/env bash
set -euo pipefail
cd /root/projects/5d
mkdir -p results/exp08_cdt

for k0 in 0.5 1.0 1.5 2.0 2.5; do
  for k5 in 0.0 0.5 1.0 1.5; do
    tag="k0_${k0}_k5_${k5}"
    echo "== exp08 $tag =="
    python3 -u src/nx5_cdt.py \
      --L 3 --kappa0 "$k0" --kappa5 "$k5" --Delta 0.5 \
      --m2 0.5 --lam 0.1 \
      --burnin 200 --sweeps 1000 --measure-every 10 \
      --seed $((525 + RANDOM % 100)) \
      --out "results/exp08_cdt/$tag" \
      --skip-curvature
  done
done
