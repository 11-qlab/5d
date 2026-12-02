#!/usr/bin/env bash
set -Eeuo pipefail
cd /root/projects/5d

SRC=src/nx5_scalar_fem.py
BAK="${SRC}.pre_spectrum_gate_v2"

echo "=== [1/4] backup $SRC -> $BAK ==="
if [[ ! -f "$BAK" ]]; then
    cp "$SRC" "$BAK"
    echo "backup created"
else
    echo "backup already exists, preserving it"
    # restore from the pristine backup so patching is idempotent
    cp "$BAK" "$SRC"
    echo "restored from backup before patching"
fi

echo
echo "=== [2/4] patching the 'n <= 500' gate to 'n <= 100000' ==="
python3 - <<'PY'
import pathlib
src = pathlib.Path("src/nx5_scalar_fem.py")
txt = src.read_text()
targets = [
    ("if n <= 500 and not args.skip_spectrum:",
     "if n <= 100000 and not args.skip_spectrum:"),
    ("if n <= 500:",
     "if n <= 100000:"),
]
hits = 0
for old, new in targets:
    if old in txt:
        txt = txt.replace(old, new)
        hits += 1
        print(f"  replaced: {old!r}")
        print(f"         -> {new!r}")
if hits == 0:
    print("  no exact match found; printing nearby lines for inspection:")
    for i, line in enumerate(txt.splitlines(), 1):
        if "500" in line and ("spectrum" in line or "skip" in line):
            print(f"  line {i}: {line}")
src.write_text(txt)
PY

echo
echo "=== [3/4] verifying the patched line ==="
grep -n "n <= 100000" "$SRC" || { echo "PATCH DID NOT LAND" >&2; exit 1; }

echo
echo "=== [4/4] re-running L=4 spectrum generation ==="
rm -rf results/exp06_spectral_L4
python3 -u "$SRC" \
  --L 4 --m2 0.5 --lam 0.1 \
  --burnin 1 --sweeps 1 --measure-every 1 \
  --seed 521 \
  --out results/exp06_spectral_L4

if [[ -s results/exp06_spectral_L4/eigenvalues.csv ]]; then
    N=$(wc -l < results/exp06_spectral_L4/eigenvalues.csv)
    echo "[SUCCESS] eigenvalues.csv written with $N lines."
else
    echo "[FAIL] eigenvalues.csv still not produced." >&2
    exit 1
fi
