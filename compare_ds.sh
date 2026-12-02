#!/usr/bin/env bash
set -euo pipefail
cd /root/projects/5d
python3 - <<'PY'
import json
import pathlib

rows = []
for L in (3, 4):
    p = pathlib.Path(f"results/exp06_spectral_L{L}/summary.json")
    if not p.exists():
        print(f"[L={L}] summary.json missing"); continue
    d = json.loads(p.read_text())
    rows.append((L, d["n_eigs"], d["sigma_window"], d["d_s_IR"],
                 d["d_s_UV"], d["status"]))

print(f"{'L':>3} {'n_eigs':>7} {'sigma_lo':>10} {'sigma_hi':>10} "
      f"{'d_s_IR':>8} {'d_s_UV':>8}  status")
for L, n, w, di, du, st in rows:
    print(f"{L:>3} {n:>7} {w[0]:>10.4g} {w[1]:>10.4g} "
          f"{di:>8.4f} {du:>8.4f}  {st}")

if len(rows) == 2:
    d3, d4 = rows[0][3], rows[1][3]
    print()
    print(f"d_s_IR(L=4) - d_s_IR(L=3) = {d4 - d3:+.4f}")
    if d4 > d3 + 0.3 and d4 > 3.5:
        print("VERDICT: monotone approach to 5 confirmed -> exp06 physics locked.")
    elif d4 > d3:
        print("VERDICT: rising but slowly; L=5 run is needed to close the gap.")
    else:
        print("VERDICT: no monotone rise -- inspect spectral_dimension.csv curves.")
PY
