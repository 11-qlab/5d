#!/usr/bin/env bash
set -euo pipefail
cd /root/projects/5d
python3 - <<'PY'
import glob, json, pathlib
rows = []
for p in glob.glob("results/exp08_cdt/k0_*_k5_*/summary.json"):
    d = json.loads(pathlib.Path(p).read_text())
    rows.append(d)
rows.sort(key=lambda d: (d["kappa5"], d["kappa0"]))
baseline = 120 * (3**5)   # 29160
print(f"baseline Freudenthal N5 (L=3) = {baseline}")
print(f"{'k0':>5} {'k5':>5} {'mean_N5':>10} {'std_N5':>8} {'Δ/base':>8} {'accept':>7}")
for d in rows:
    n5 = d["mean_N5"]; s5 = d["std_N5"]
    drift = (n5 - baseline) / baseline
    print(f"{d['kappa0']:>5.1f} {d['kappa5']:>5.1f} {n5:>10.1f} {s5:>8.1f} {drift:>+8.3f} {d['mean_acceptance']:>7.3f}")
PY
