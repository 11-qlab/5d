#!/usr/bin/env bash
set -Eeuo pipefail
cd /root/projects/5d

echo "=== lines mentioning spectrum / skip / size thresholds ==="
grep -nEi "spectrum|skip|too large|max[_-]?size|if .*N0|if .*vertices|if .*n_vertices" \
     src/nx5_scalar_fem.py | head -60

echo
echo "=== CLI flags visible from --help ==="
python3 -u src/nx5_scalar_fem.py --help 2>&1 | grep -Ei "spectrum|size|max" || echo "(none)"
