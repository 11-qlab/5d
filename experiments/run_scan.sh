#!/usr/bin/env bash
set -euo pipefail

cd "$HOME/projects/5d"

L="${L:-3}"
BURNIN="${BURNIN:-100}"
SWEEPS="${SWEEPS:-300}"

for M2 in 0.1 0.5 1.0
do
    for LAMBDA in 0.0 0.1 0.5 1.0
    do
        NAME="m2_${M2}_lambda_${LAMBDA}"

        echo "=================================="
        echo "5D EXPERIMENT: $NAME"
        echo "=================================="

        python3 src/nx5_scalar_fem.py \
          --L "$L" \
          --m2 "$M2" \
          --lam "$LAMBDA" \
          --burnin "$BURNIN" \
          --sweeps "$SWEEPS" \
          --measure-every 5 \
          --seed 521 \
          --skip-spectrum \
          --out "results/scan/$NAME"
    done
done

echo "5D parameter scan finished."
