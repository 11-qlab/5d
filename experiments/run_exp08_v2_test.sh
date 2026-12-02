#!/usr/bin/env bash
set -Eeuo pipefail
cd /root/projects/5d

echo "========================================"
echo " Step 0: Pachner move unit tests (L=3)"
echo "========================================"
python3 -u validation/test_pachner.py

echo
echo "========================================"
echo " Step 1: L=3 quick CDT run (must show DYNAMICAL)"
echo "========================================"
python3 -u src/nx5_cdt.py \
  --L 3 \
  --kappa0 2.0 --kappa5 0.5 --Delta 0.1 --gamma 0.01 \
  --moves-per-sweep 15 \
  --burnin 20 --sweeps 60 --measure-every 5 \
  --seed 525 \
  --out results/exp08_v2_test

echo
echo "========================================"
echo " Quick verdict:"
echo "========================================"
python3 - <<'PY'
import json
d = json.load(open("results/exp08_v2_test/summary.json"))
print(f"  status        = {d['status']}")
print(f"  mean_N5       = {d['mean_N5']:.2f}  (baseline 29160)")
print(f"  std_N5        = {d['std_N5']:.2f}")
print(f"  min/max N5    = {d['min_N5']:.0f} / {d['max_N5']:.0f}")
print(f"  accept (2,5)  = {d['accept_2_5']:.4f}")
print(f"  accept (5,2)  = {d['accept_5_2']:.4f}")
if d['status'] == 'DYNAMICAL':
    print()
    print("  RESULT: geometry is DYNAMICAL — the frozen-N5 bug is fixed.")
else:
    print()
    print("  RESULT: still frozen — debug needed.")
PY
