#!/usr/bin/env bash
set -euo pipefail

./exp09_z2_symmetry_breaking.sh
./exp10_backreaction_scan.sh
./exp11_spectral_volume_fss.sh
./exp12_causal_foliation.sh
./exp13_quartic_coupling_scan.sh

python3 analyze_ensembles.py \
  --root results \
  --out-json results/ensemble_report.json \
  --out-csv results/ensemble_report.csv

echo "All coupled 5D experiments and ensemble analysis complete."
