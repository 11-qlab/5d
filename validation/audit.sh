#!/usr/bin/env bash
set -euo pipefail

cd "$HOME/projects/5d"

echo "===== NX5 FILES ====="
find . -maxdepth 3 -type f | sort

echo
echo "===== PYTHON ====="
python3 --version

echo
echo "===== NUMPY ====="
python3 -c 'import numpy; print(numpy.__version__)'

echo
echo "===== RESULTS ====="
find results -name summary.json -print

echo
echo "===== GEOMETRY TESTS ====="
find results -name geometry_tests.json -exec sh -c '
    echo "---- $1"
    cat "$1"
' _ {} \;

echo
echo "===== SHA256 ====="
find src experiments validation -type f -print0 |
    sort -z |
    xargs -0 sha256sum
