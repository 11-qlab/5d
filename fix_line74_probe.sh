#!/usr/bin/env bash
set -euo pipefail

cd ~/projects/5d

python3 - << 'PY'
path = "demand_5d_probe.py"
with open(path, "r") as f:
    lines = f.readlines()

print("--- Lines 55..85 before fix ---")
for idx in range(max(0, 54), min(len(lines), 85)):
    print(f"{idx+1:3d}: {lines[idx]!r}")

# Repair indentation around total_action / traj_rows.append
fixed = []
i = 0
while i < len(lines):
    line = lines[i]
    stripped = line.lstrip(" ")
    if stripped.startswith("traj_rows.append(") and idx >= 0:
        # Determine expected indent from preceding statement in the same block
        prev_indent = None
        for j in range(len(fixed) - 1, -1, -1):
            ps = fixed[j].strip()
            if ps and not ps.startswith("#"):
                prev_indent = fixed[j][: len(fixed[j]) - len(fixed[j].lstrip(" "))]
                if ps.endswith(":"):
                    prev_indent += "    "
                break
        if prev_indent is not None:
            # Consume the full traj_rows.append([...]) call and align its closing bracket/paren
            buf = [prev_indent + stripped]
            depth = buf[-1].count("(") - buf[-1].count(")") + buf[-1].count("[") - buf[-1].count("]")
            i += 1
            while i < len(lines) and depth > 0:
                sub = lines[i].strip()
                if sub.startswith(("]", ")")):
                    item_indent = prev_indent
                else:
                    item_indent = prev_indent + "    "
                aligned = f"{item_indent}{sub}\n"
                buf.append(aligned)
                depth += aligned.count("(") - aligned.count(")") + aligned.count("[") - aligned.count("]")
                i += 1
            fixed.extend(buf)
            continue
    fixed.append(line)
    i += 1

with open(path, "w") as f:
    f.writelines(fixed)
PY

python3 -m py_compile demand_5d_probe.py
./run_balanced_demand_probe.sh
