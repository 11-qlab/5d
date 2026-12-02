#!/usr/bin/env bash
set -Eeuo pipefail
cd /root/projects/5d
name="exp08_cdt_scan"
bash experiments/run_exp08_cdt_scan.sh 2>&1 | tee "logs/${name}.log"
echo "Exit status: ${PIPESTATUS[0]}"
