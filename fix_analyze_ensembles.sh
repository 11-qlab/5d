#!/usr/bin/env bash
set -euo pipefail

python3 - << 'PY'
path = "analyze_ensembles.py"
with open(path, "r") as f:
    src = f.read()

old = "sem_phi2 = (std_phi2 / math.sqrt(neff_phi2)) if std_phi2 is not None and neff_mag > 0 else None"
new = "sem_phi2 = (std_phi2 / math.sqrt(neff_mag)) if std_phi2 is not None and neff_mag > 0 else None"
assert old in src, "Expected line not found"
src = src.replace(old, new, 1)

with open(path, "w") as f:
    f.write(src)
print("Patched analyze_ensembles.py successfully.")
PY
