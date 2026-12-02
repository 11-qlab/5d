#!/usr/bin/env bash
set -euo pipefail

OUT_ROOT="results/exp10_live_backreaction"
mkdir -p "$OUT_ROOT"

XIS=("-0.5" "0.0" "0.5" "1.0")
KAPPA5S=("-0.02" "0.0" "0.02")

for xi in "${XIS[@]}"; do
  for k5 in "${KAPPA5S[@]}"; do
    tag="xi_${xi}_kappa5_${k5}"
    run_dir="${OUT_ROOT}/${tag}"
    echo "=== [EXP10-LIVE] ${tag} ==="
    python3 ./nx5_coupled_engine.py \
      --L 3 \
      --jitter 0.02 \
      --m2 -0.5 \
      --lam 0.20 \
      --xi "$xi" \
      --kappa5 "$k5" \
      --gamma-vol 0.04 \
      --p-move25 0.55 \
      --geom-attempts 24 \
      --burnin 60 \
      --sweeps 180 \
      --measure-every 6 \
      --seed 521 \
      --skip-spectrum \
      --out "$run_dir" > /dev/null

    python3 - << PY >> "${OUT_ROOT}/exp10_live_summary.txt" 2>/dev/null || true
import json
with open("${run_dir}/summary.json") as f:
    s = json.load(f)
print(
    f"xi={s['xi']:+5.2f}  kappa5={s['kappa5']:+6.3f}  "
    f"N5_init={s['n5_init']}  N5_final={s['n5_final']}  "
    f"mean_N5={s['mean_n5']:8.2f}  std_N5={s['std_n5']:6.3f}  "
    f"<phi2>={s['mean_phi2']:8.4f}  <|phi|>={s['abs_magnetization']:7.4f}  "
    f"cov(R,phi2)={s['mean_curv_phi2_cov']:+8.4f}  "
    f"acc25={s['mean_acc_25']:.3f}  acc52={s['mean_acc_52']:.3f}"
)
PY
  done
done

python3 - << 'PY'
import csv, json, glob, os

rows = []
for p in sorted(glob.glob("results/exp10_live_backreaction/*/summary.json")):
    with open(p) as f:
        s = json.load(f)
    rows.append([
        os.path.basename(os.path.dirname(p)),
        s["xi"],
        s["kappa5"],
        s["n5_init"],
        s["n5_final"],
        s["mean_n5"],
        s["std_n5"],
        s["mean_phi2"],
        s["abs_magnetization"],
        s["mean_curv_phi2_cov"],
        s["mean_acc_25"],
        s["mean_acc_52"],
    ])

out_csv = "results/exp10_live_backreaction/exp10_live_summary.csv"
with open(out_csv, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow([
        "run", "xi", "kappa5", "n5_init", "n5_final",
        "mean_n5", "std_n5", "mean_phi2", "abs_magnetization",
        "mean_curv_phi2_cov", "mean_acc_25", "mean_acc_52"
    ])
    w.writerows(rows)
print(f"Wrote {len(rows)} rows to {out_csv}")
PY

echo "Live EXP10 backreaction scan complete."
