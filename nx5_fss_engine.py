#!/usr/bin/env python3

import argparse
import csv
import json
import os
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", default="./nx5_coupled_engine.py")
    parser.add_argument("--L-list", nargs="+", type=int, default=[3, 4])
    parser.add_argument("--m2", type=float, default=-0.5)
    parser.add_argument("--lam", type=float, default=0.25)
    parser.add_argument("--xi", type=float, default=0.20)
    parser.add_argument("--kappa5", type=float, default=0.01)
    parser.add_argument("--gamma-vol", type=float, default=0.10)
    parser.add_argument("--step", type=float, default=0.55)
    parser.add_argument("--geom-attempts", type=int, default=12)
    parser.add_argument("--burnin", type=int, default=100)
    parser.add_argument("--sweeps", type=int, default=300)
    parser.add_argument("--measure-every", type=int, default=5)
    parser.add_argument("--seed", type=int, default=521)
    parser.add_argument("--out", default="results/exp17_fss_scan")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    fss_rows = []

    for L in args.L_list:
        run_dir = os.path.join(args.out, f"L_{L}")
        cmd = [
            sys.executable,
            args.engine,
            "--L", str(L),
            "--jitter", "0.02",
            "--m2", str(args.m2),
            "--lam", str(args.lam),
            "--xi", str(args.xi),
            "--kappa5", str(args.kappa5),
            "--gamma-vol", str(args.gamma_vol),
            "--step", str(args.step),
            "--geom-attempts", str(args.geom_attempts),
            "--burnin", str(args.burnin),
            "--sweeps", str(args.sweeps),
            "--measure-every", str(args.measure_every),
            "--seed", str(args.seed),
            "--out", run_dir,
        ]
        if (L ** 5) > 500:
            cmd.append("--skip-spectrum")

        print(f"=== Running FSS for L={L} ===")
        subprocess.run(cmd, check=True)

        with open(os.path.join(run_dir, "summary.json"), "r") as f:
            s = json.load(f)

        fss_rows.append({
            "L": L,
            "vertices_init": s.get("vertices_init"),
            "vertices_final": s.get("vertices_final"),
            "n5_init": s.get("n5_init"),
            "mean_n5": s.get("mean_n5"),
            "std_n5": s.get("std_n5"),
            "mean_phi2": s.get("mean_phi2"),
            "abs_magnetization": s.get("abs_magnetization"),
            "susceptibility_proxy": s.get("susceptibility_proxy"),
            "binder_cumulant": s.get("binder_cumulant"),
            "mean_curv_phi2_cov": s.get("mean_curv_phi2_cov"),
            "mean_acc_25": s.get("mean_acc_25"),
            "mean_acc_52": s.get("mean_acc_52"),
        })

    csv_path = os.path.join(args.out, "fss_scaling.csv")
    json_path = os.path.join(args.out, "fss_scaling.json")

    with open(json_path, "w") as f:
        json.dump(fss_rows, f, indent=2)

    if fss_rows:
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(fss_rows[0].keys()))
            writer.writeheader()
            writer.writerows(fss_rows)

    print(f"FSS summary saved to {csv_path} and {json_path}")


if __name__ == "__main__":
    main()
