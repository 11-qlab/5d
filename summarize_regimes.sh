#!/usr/bin/env bash
set -euo pipefail

python3 - << 'PY'
import csv
import json
from collections import defaultdict
import numpy as np

csv_path = "results/ensemble_report.csv"
rank_path = "results/anomalies_rank.json"

with open(csv_path, newline="") as f:
    rows = list(csv.DictReader(f))

print(f"Total rows in {csv_path}: {len(rows)}")
if rows:
    print("Columns:", list(rows[0].keys()))
    groups = defaultdict(list)
    for r in rows:
        label = r.get("run") or r.get("experiment") or r.get("path") or r.get("dir") or "unknown"
        top_group = str(label).split("/")[0]
        groups[top_group].append(r)

    numeric_cols = [
        k for k in rows[0].keys()
        if k not in {"run", "experiment", "path", "dir", "geometry", "status"}
    ]
    for grp, g_rows in sorted(groups.items()):
        print(f"\n=== Group: {grp} (n={len(g_rows)}) ===")
        for col in numeric_cols[:10]:
            vals = []
            for gr in g_rows:
                try:
                    v = float(gr[col])
                    if np.isfinite(v):
                        vals.append(v)
                except (ValueError, TypeError):
                    pass
            if vals:
                print(f"  {col:22s}: mean={np.mean(vals):10.4f}  min={np.min(vals):10.4f}  max={np.max(vals):10.4f}")

with open(rank_path) as f:
    ranked = json.load(f)

print("\n=== Top Anomalies from anomalies_rank.json ===")
items = ranked if isinstance(ranked, list) else ranked.get("top", ranked.get("anomalies", ranked))
if isinstance(items, list):
    for idx, item in enumerate(items[:15], 1):
        print(f"  {idx:2d}. {item}")
else:
    print(json.dumps(items, indent=2)[:1500])
PY
