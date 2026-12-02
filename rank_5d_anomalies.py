#!/usr/bin/env python3

import argparse
import glob
import json
import os


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="results")
    parser.add_argument("--out", default="results/anomalies_rank.json")
    args = parser.parse_args()

    findings = []
    for path in sorted(glob.glob(os.path.join(args.root, "**", "*.json"), recursive=True)):
        if os.path.basename(path) in {"geometry_tests.json", "ensemble_report.json", "fss_scaling.json", "anomalies_rank.json"}:
            continue
        with open(path, "r") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            continue

        rel = os.path.relpath(os.path.dirname(path), args.root)
        score = 0.0
        notes = []

        cov = data.get("mean_curv_phi2_cov")
        if isinstance(cov, (int, float)):
            score += abs(cov) * 100.0
            notes.append(f"|curv_phi2_cov|={abs(cov):.5f}")

        aniso = data.get("mean_slice_anisotropy")
        if isinstance(aniso, (int, float)):
            score += aniso * 50.0
            notes.append(f"slice_aniso={aniso:.5f}")

        ipr = data.get("mean_ipr_phi2")
        base_ipr = data.get("baseline_uniform_ipr")
        if isinstance(ipr, (int, float)) and isinstance(base_ipr, (int, float)) and base_ipr > 0:
            ratio = ipr / base_ipr
            score += max(0.0, ratio - 1.0) * 10.0
            notes.append(f"ipr_ratio={ratio:.3f}x")

        findings.append({
            "run": rel,
            "file": os.path.basename(path),
            "anomaly_score": round(score, 5),
            "signals": notes,
        })

    findings.sort(key=lambda x: x["anomaly_score"], reverse=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(findings[:25], f, indent=2)

    print(f"Ranked {len(findings)} summary files; top 10 written to {args.out}:")
    for item in findings[:10]:
        print(f"  [{item['anomaly_score']:.4f}] {item['run']} -> {', '.join(item['signals']) or 'baseline'}")


if __name__ == "__main__":
    main()
