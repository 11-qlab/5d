#!/usr/bin/env bash
set -euo pipefail

cd ~/projects/5d

OUT_ROOT="results/fss_kappa5_scan"
mkdir -p "$OUT_ROOT"

LS=("3" "4")
KAPPA5S=("-0.04" "-0.02" "0.0" "0.02" "0.04")

for L in "${LS[@]}"; do
  # Keep L=4 sweeps/attempts lighter so it finishes well within session limits
  if [ "$L" = "3" ]; then
    BURNIN=20
    SWEEPS=35
    ATTEMPTS=24
  else
    BURNIN=12
    SWEEPS=20
    ATTEMPTS=14
  fi

  for k5 in "${KAPPA5S[@]}"; do
    tag="L_${L}_kappa5_${k5}"
    run_dir="${OUT_ROOT}/${tag}"
    summary_file="${run_dir}/frontier_5d_summary.json"

    if python3 - "$summary_file" << 'PY' 2>/dev/null
import json, sys
with open(sys.argv[1]) as f:
    d = json.load(f)
assert "scaling_and_phases" in d and "spectral_dimension" in d
PY
    then
      echo "[SKIP] ${tag} already completed."
      continue
    fi

    rm -rf "$run_dir"
    mkdir -p "$run_dir"
    echo "[RUN]  ${tag} (L=${L}, kappa5=${k5}, burnin=${BURNIN}, sweeps=${SWEEPS}, attempts=${ATTEMPTS})..."
    python3 ./frontier_5d_probe.py \
      --L "$L" \
      --jitter 0.02 \
      --m2 -0.5 \
      --lam 0.20 \
      --xi 0.25 \
      --kappa5 "$k5" \
      --gamma-vol 0.08 \
      --beta-gauge 1.5 \
      --burnin "$BURNIN" \
      --sweeps "$SWEEPS" \
      --geom-attempts "$ATTEMPTS" \
      --seed 521 \
      --out "$run_dir" > /dev/null
  done
done

python3 - << 'PY'
import csv
import json
import os

out_root = "results/fss_kappa5_scan"
ls = ["3", "4"]
k5s = ["-0.04", "-0.02", "0.0", "0.02", "0.04"]

records = []
for L in ls:
    for k5 in k5s:
        tag = f"L_{L}_kappa5_{k5}"
        p = os.path.join(out_root, tag, "frontier_5d_summary.json")
        if not os.path.exists(p):
            continue
        with open(p) as f:
            d = json.load(f)
        sp = d.get("scaling_and_phases", {})
        sd = d.get("spectral_dimension", {})

        # Grab representative short, mid, and long diffusion d_S windows if present
        dS_short = sd.get("dS_at_0.05_to_0.1", sd.get("dS_at_0.1_to_0.25", float("nan")))
        dS_mid = sd.get("dS_at_0.25_to_0.5", sd.get("dS_at_0.5_to_1.0", float("nan")))
        dS_long = sd.get("dS_at_1.0_to_2.0", sd.get("dS_at_2.0_to_4.0", float("nan")))

        records.append({
            "tag": tag,
            "L": int(L),
            "kappa5": float(k5),
            "n5_final": d.get("n5_final", -1),
            "U4_aniso": sp.get("binder_U4_anisotropy", float("nan")),
            "U4_phi2": sp.get("binder_U4_phi2", float("nan")),
            "chi_aniso": sp.get("susceptibility_anisotropy", float("nan")),
            "aniso_mean": sp.get("mean_slice_anisotropy", float("nan")),
            "dS_short": dS_short,
            "dS_mid": dS_mid,
            "dS_long": dS_long,
        })

csv_out = os.path.join(out_root, "fss_kappa5_comparison.csv")
with open(csv_out, "w", newline="") as f:
    w = csv.DictWriter(
        f,
        fieldnames=[
            "tag", "L", "kappa5", "n5_final",
            "U4_aniso", "U4_phi2", "chi_aniso", "aniso_mean",
            "dS_short", "dS_mid", "dS_long",
        ],
    )
    w.writeheader()
    w.writerows(records)

print("\n=== FSS Comparison: Binder Cumulant U4 & Spectral Dimension d_S(sigma) ===")
print(
    f"{'L':>2s}  {'kappa5':>7s}  {'N5':>7s}  {'U4_aniso':>9s}  {'U4_phi2':>9s}  "
    f"{'chi_aniso':>10s}  {'dS_short':>8s}  {'dS_mid':>8s}  {'dS_long':>8s}"
)
for r in records:
    print(
        f"{r['L']:2d}  {r['kappa5']:+7.3f}  {r['n5_final']:7d}  "
        f"{r['U4_aniso']:+9.4f}  {r['U4_phi2']:+9.4f}  "
        f"{r['chi_aniso']:10.4f}  {r['dS_short']:8.3f}  {r['dS_mid']:8.3f}  {r['dS_long']:8.3f}"
    )
print(f"\nSaved comparison CSV -> {csv_out}")
PY
