#!/usr/bin/env bash
set -euo pipefail
cd /root/projects/5d

# Tuned window covers the finite-volume plateau:
#   sigma in [1/lambda_max, 2/lambda_1]
WINDOW_FLAGS="--uv-factor 1.0 --ir-factor 0.5 --n-sigma 80"

for L in 3 4; do
  echo
  echo "=== exp06 L=$L : FEM eigenvalues ==="

  # Try --max-spectrum-size if available; if not, rely on the patched default
  MAXFLAG=""
  if python3 -u src/nx5_scalar_fem.py --help 2>&1 | grep -q "max-spectrum-size"; then
      MAXFLAG="--max-spectrum-size 4096"
  fi

  python3 -u src/nx5_scalar_fem.py \
    --L "$L" --m2 0.5 --lam 0.1 \
    --burnin 1 --sweeps 1 --measure-every 1 \
    --seed 521 $MAXFLAG \
    --out "results/exp06_spectral_L${L}"

  EIG="results/exp06_spectral_L${L}/eigenvalues.csv"
  if [[ ! -s "$EIG" ]]; then
      echo "[exp06] ERROR: $EIG not produced for L=$L." >&2
      echo "[exp06] Run fix_spectrum_gate.sh first." >&2
      exit 1
  fi

  echo "=== exp06 L=$L : spectral dimension ==="
  python3 -u src/exp06_spectral_dim.py \
    --eigs "$EIG" \
    --out  "results/exp06_spectral_L${L}" \
    $WINDOW_FLAGS
done

echo
echo "=== summary comparison ==="
for L in 3 4; do
  echo "--- L=$L ---"
  python3 - <<PY
import json
d = json.load(open("results/exp06_spectral_L${L}/summary.json"))
print(f"  n_eigs        = {d['n_eigs']}")
print(f"  sigma_window  = {d['sigma_window']}")
print(f"  d_s_IR        = {d['d_s_IR']:.4f}")
print(f"  d_s_UV        = {d['d_s_UV']:.4f}")
print(f"  status        = {d['status']}")
PY
done
