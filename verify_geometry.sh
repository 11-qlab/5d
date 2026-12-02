#!/usr/bin/env bash
set -Eeuo pipefail
cd /root/projects/5d
python3 validation/check_geometry_exp06.py 2>&1 | tee "logs/check_geometry.log"
echo "Exit status: ${PIPESTATUS[0]}"
