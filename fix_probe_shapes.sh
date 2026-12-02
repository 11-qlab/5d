#!/usr/bin/env bash
set -euo pipefail

cd ~/projects/5d

python3 - << 'PY'
path = "demand_5d_probe.py"
with open(path, "r") as f:
    src = f.read()

# Ensure Kphi and Mphi are always freshly computed from current K, M, and phi before total_action
target = "s_tot, s_mat, s_geom = total_action("
replacement = """Kphi = K @ phi
        Mphi = M @ phi
        s_tot, s_mat, s_geom = total_action("""

if "Kphi = K @ phi\n        Mphi = M @ phi\n        s_tot, s_mat, s_geom = total_action(" not in src:
    assert target in src, f"Could not find '{target}' in {path}"
    src = src.replace(target, replacement, 1)
    with open(path, "w") as f:
        f.write(src)
    print("Patched demand_5d_probe.py to refresh Kphi and Mphi from current (K, M, phi) before total_action.")
else:
    print("demand_5d_probe.py already refreshes Kphi and Mphi before total_action.")
PY

./run_balanced_demand_probe.sh
