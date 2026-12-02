#!/usr/bin/env bash
set -Eeuo pipefail
cd /root/projects/5d

SRC=src/nx5_scalar_fem.py
BAK="${SRC}.pre_spectrum_fix"
[[ -f "$BAK" ]] || cp "$SRC" "$BAK"

# Case A: a --max-spectrum-size flag exists -> no source edit needed
if python3 -u "$SRC" --help 2>&1 | grep -q "max-spectrum-size"; then
    echo "[fix] --max-spectrum-size flag detected; no source edit needed."
    echo "      Will pass --max-spectrum-size 4096 at run time."
    exit 0
fi

# Case B: hard-coded threshold - bump it.  We match a numeric comparison
#         inside a line mentioning 'spectrum' or 'too large'.
python3 - <<'PY'
import pathlib, re, sys
src = pathlib.Path("src/nx5_scalar_fem.py")
txt = src.read_text()
orig = txt

# Replace 'N > 512' / 'N > 512.' / 'N > 512:' style thresholds up to 2048
# with a much larger ceiling.  Restrict to lines near a 'spectrum' context
# or matching 'skip' to avoid touching unrelated code.
lines = txt.splitlines()
changed = 0
for i, l in enumerate(lines):
    if "spectrum" in l.lower() or "skip" in l.lower() or "too large" in l.lower():
        m = re.search(r"([A-Za-z_][A-Za-z0-9_]*\s*>\s*)(\d{3,5})", l)
        if m and int(m.group(2)) <= 2048:
            new_l = re.sub(r"([A-Za-z_][A-Za-z0-9_]*\s*>\s*)\d{3,5}",
                           lambda mm: f"{mm.group(1)}100000",
                           l)
            lines[i] = new_l
            changed += 1
txt = "\n".join(lines)
if changed:
    src.write_text(txt)
    print(f"[fix] bumped {changed} spectrum-size threshold(s) to 100000.")
else:
    print("[fix] no obvious numeric threshold found near 'spectrum'; "
          "inspect diagnose_spectrum_gate.log manually.")
PY

# Case C: verify by re-running the L=4 spectrum
echo "[verify] re-running L=4 spectrum generation..."
python3 -u src/nx5_scalar_fem.py \
  --L 4 --m2 0.5 --lam 0.1 \
  --burnin 1 --sweeps 1 --measure-every 1 \
  --seed 521 --out results/exp06_spectral_L4
ls -l results/exp06_spectral_L4/eigenvalues.csv 2>/dev/null \
  && echo "[fix] SUCCESS: L=4 eigenvalues.csv written." \
  || echo "[fix] STILL FAILING: inspect logs and source manually."
