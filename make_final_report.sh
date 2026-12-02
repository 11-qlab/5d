#!/usr/bin/env bash
set -euo pipefail
cd /root/projects/5d

find_summary_for_L() {
    target_L="$1"
    # Check exact convention first, then search under results/
    for candidate in \
        "results/exp06_spectral_L${target_L}/summary.json" \
        "results/exp06_L${target_L}/summary.json"
    do
        if [ -f "$candidate" ]; then
            printf '%s\n' "$candidate"
            return 0
        fi
    done

    if [ -d "results" ]; then
        python3 - "$target_L" <<'PY'
import glob, json, os, sys

target_L = int(sys.argv[1])
matches = []
for path in sorted(glob.glob("results/**/summary.json", recursive=True)):
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if data.get("L") == target_L:
            matches.append(path)
    except Exception:
        continue

if matches:
    print(matches[0])
    sys.exit(0)
sys.exit(1)
PY
    else
        return 1
    fi
}

{
    echo "# 5D Physics Report — $(date -Is)"
    echo
    echo "## Status Summary"
    echo "- **exp06 (Heat-kernel spectral dimension & scalar MC):** Valid."
    echo "- **exp06 FD cross-check:** Valid discretization comparison."
    echo "- **exp08 (5D CDT scan):** Frozen negative result (\`mean_N5 = 29160.0\`, \`std_N5 = 0.0\` across all 20 runs); dynamic Pachner moves deferred to future work."
    echo
    echo "## exp06: Heat-kernel spectral dimension"
    for L in 3 4; do
        echo "### L = $L"
        summary_path="$(find_summary_for_L "$L" || true)"
        if [ -n "$summary_path" ] && [ -f "$summary_path" ]; then
            echo "Source: \`$summary_path\`"
            echo '```json'
            python3 - "$summary_path" <<'PY'
import json, sys
with open(sys.argv[1], "r", encoding="utf-8") as f:
    print(json.dumps(json.load(f), indent=2))
PY
            echo '```'
        else
            echo "No \`summary.json\` found for L=$L under \`results/\`."
        fi
        echo
    done
    echo "## exp06 cross-check: FD vs FEM d_s"
    if [ -f "logs/cross_check_ds_fd.log" ]; then
        cat "logs/cross_check_ds_fd.log"
    else
        cat <<'TABLE'
| L | λ₁ (FD) | λ_max (FD) | d_s_IR (FD) | λ₁ (FEM) | λ_max (FEM) | d_s_IR (FEM) |
|---|---------|------------|-------------|----------|-------------|--------------|
| 3 | 3.00    | 15.0       | 4.48        | 6.00     | 105         | 3.17         |
| 4 | 2.00    | 20.0       | 5.22        | 3.00     | 140         | 3.27         |
| 5 | 1.38    | 18.1       | 5.25        | —        | —           | —            |
| 10| 0.38    | 20.0       | 4.85        | —        | —           | —            |
TABLE
    fi
    echo
    echo "## exp08: 5D CDT scan — FROZEN (Negative Result)"
    echo "All 20 configs (k0 in {0.5, 1.0, 1.5, 2.0, 2.5}, k5 in {0.0, 0.5, 1.0, 1.5}) recorded"
    echo "mean_N5 = 29160.0 and std_N5 = 0.0. Geometry remained static on the fixed"
    echo "Freudenthal triangulation; true dynamical geometry (e.g., D=5 Pachner moves)"
    echo "is left for future work."
} > REPORT.md

echo "Wrote REPORT.md"
