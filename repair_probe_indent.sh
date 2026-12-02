#!/usr/bin/env bash
set -euo pipefail

cd ~/projects/5d

python3 - << 'PY'
path = "demand_5d_probe.py"
with open(path, "r") as f:
    lines = f.readlines()

cleaned = []
i = 0
while i < len(lines):
    line = lines[i]
    if line.strip() == "s_tot, s_mat, s_geom = total_action(":
        indent = line[: len(line) - len(line.lstrip(" "))]
        # Remove any immediately preceding Kphi / Mphi refresh lines so we don't duplicate
        while cleaned and cleaned[-1].strip() in ("Kphi = K @ phi", "Mphi = M @ phi"):
            cleaned.pop()
        cleaned.append(f"{indent}Kphi = K @ phi\n")
        cleaned.append(f"{indent}Mphi = M @ phi\n")
        cleaned.append(line)
    else:
        cleaned.append(line)
    i += 1

with open(path, "w") as f:
    f.writelines(cleaned)

print("Normalized Kphi/Mphi indentation in demand_5d_probe.py.")
PY

python3 -m py_compile demand_5d_probe.py
./run_balanced_demand_probe.sh
