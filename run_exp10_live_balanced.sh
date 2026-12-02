#!/usr/bin/env bash
set -euo pipefail

cd ~/projects/5d

OUT_ROOT="results/exp10_live_backreaction"
BACKUP_DIR="results/exp10_live_backreaction_drift_backup"

# Preserve the old one-way drift scan once, then start fresh for balanced two-way runs
if [ -d "$OUT_ROOT" ] && [ ! -d "$BACKUP_DIR" ]; then
  mv "$OUT_ROOT" "$BACKUP_DIR"
  echo "[BACKUP] Moved previous drift scan to $BACKUP_DIR"
fi

mkdir -p "$OUT_ROOT"

XIS=("-0.5" "0.0" "0.5" "1.0")
KAPPA5S=("-0.02" "0.0" "0.02")

for xi in "${XIS[@]}"; do
  for k5 in "${KAPPA5S[@]}"; do
    tag="xi_${xi}_kappa5_${k5}"
    run_dir="${OUT_ROOT}/${tag}"
    summary_file="${run_dir}/summary.json"

    # Skip only if summary.json exists and parses cleanly
    if python3 - "$summary_file" << 'PY' 2>/dev/null
import json, sys
with open(sys.argv[1]) as f:
    d = json.load(f)
assert "mean_n5" in d and "mean_phi2" in d
PY
    then
      echo "[SKIP] ${tag} already completed."
      continue
    fi

    rm -rf "$run_dir"
    mkdir -p "$run_dir"
    echo "[RUN]  ${tag}..."
    python3 ./nx5_coupled_engine.py \
      --L 3 \
      --jitter 0.02 \
      --m2 -0.5 \
      --lam 0.20 \
      --xi "$xi" \
      --kappa5 "$k5" \
      --gamma-vol 0.04 \
      --p-move25 0.50 \
      --geom-attempts 28 \
      --burnin 60 \
      --sweeps 180 \
      --measure-every 6 \
      --seed 521 \
      --skip-spectrum \
      --out "$run_dir" > /dev/null
  done
done

# Rebuild deterministic summary files from all completed runs
python3 - << 'PY'
import csv, json, os

out_root = "results/exp10_live_backreaction"
txt_path = os.path.join(out_root, "exp10_live_summary.txt")
csv_path = os.path.join(out_root, "exp10_live_summary.csv")

xis = ["-0.5", "0.0", "0.5", "1.0"]
k5s = ["-0.02", "0.0", "0.02"]

rows = []
lines = []

for xi in xis:
    for k5 in k5s:
        tag = f"xi_{xi}_kappa5_{k5}"
        s_path = os.path.join(out_root, tag, "summary.json")
        if not os.path.exists(s_path):
            continue
        with open(s_path) as f:
            s = json.load(f)
        line = (
            f"xi={s['xi']:+5.2f}  kappa5={s['kappa5']:+6.3f}  "
            f"N5_init={s['n5_init']}  N5_final={s['n5_final']}  "
            f"mean_N5={s['mean_n5']:8.2f}  std_N5={s['std_n5']:6.3f}  "
            f"<phi2>={s['mean_phi2']:8.4f}  <|phi|>={s['abs_magnetization']:7.4f}  "
            f"cov(R,phi2)={s['mean_curv_phi2_cov']:+8.4f}  "
            f"acc25={s['mean_acc_25']:.3f}  acc52={s['mean_acc_52']:.3f}"
        )
        lines.append(line)
        rows.append([
            tag,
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

with open(txt_path, "w") as f:
    f.write("\n".join(lines) + ("\n" if lines else ""))

with open(csv_path, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow([
        "run", "xi", "kappa5", "n5_init", "n5_final",
        "mean_n5", "std_n5", "mean_phi2", "abs_magnetization",
        "mean_curv_phi2_cov", "mean_acc_25", "mean_acc_52"
    ])
    w.writerows(rows)

print(f"Aggregated {len(rows)} completed balanced EXP10-LIVE runs -> {txt_path} & {csv_path}")
PY
