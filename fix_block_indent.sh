#!/usr/bin/env bash
set -euo pipefail

cd ~/projects/5d

python3 - << 'PY'
path = "demand_5d_probe.py"
with open(path, "r") as f:
    lines = f.readlines()

out = []
i = 0
while i < len(lines):
    s = lines[i].lstrip(" ")
    if s in ("Kphi = K @ phi\n", "Mphi = M @ phi\n"):
        # Ensure 12-space indent inside `if prod_step % args.measure_every == 0:`
        out.append("            " + s)
        i += 1
        continue
    if s.startswith("s_tot, s_mat, s_geom = total_action("):
        out.append("            " + s)
        i += 1
        while i < len(lines):
            arg_line = lines[i].strip()
            if arg_line == ")":
                out.append("            )\n")
                i += 1
                break
            out.append("                " + arg_line + "\n")
            i += 1
        continue
    out.append(lines[i])
    i += 1

with open(path, "w") as f:
    f.writelines(out)

print("Aligned total_action block to 12 spaces.")
PY

python3 -m py_compile demand_5d_probe.py
./run_balanced_demand_probe.sh
