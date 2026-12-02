#!/usr/bin/env python3

import argparse
import csv
import json
import os

import numpy as np

from nx5_coupled_engine import (
    assemble_fem_matrices,
    build_initial_complex,
    local_curvature_proxy,
    spectral_dimension,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--L", type=int, default=3)
    parser.add_argument("--jitter", type=float, default=0.02)
    parser.add_argument("--m2", type=float, default=-0.8)
    parser.add_argument("--lam", type=float, default=0.25)
    parser.add_argument("--xi", type=float, default=0.25)
    parser.add_argument("--phi-rms", type=float, default=0.75)
    parser.add_argument("--seed", type=int, default=521)
    parser.add_argument("--out", default="results/exp16_effective_ds")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    vertices, simplices, _ = build_initial_complex(args.L, jitter=args.jitter, rng=rng)
    K, M, _ = assemble_fem_matrices(vertices, simplices)
    weights = np.sum(M, axis=1)
    R_local, _ = local_curvature_proxy(vertices, simplices, weights)

    # Effective mass-squared shift per vertex in broken/condensed background:
    # m_eff^2(i) = m2 + xi * R_i + 0.5 * lam * phi_rms^2
    shift = args.m2 + args.xi * R_local + 0.5 * args.lam * (args.phi_rms ** 2)
    # Shift floor slightly above -min_eig(K,M) so operator remains positive semi-definite for heat trace
    K_eff = K + np.diag(np.maximum(shift, 0.0) * weights)

    C = np.linalg.cholesky(M)
    A_bare = np.linalg.solve(C, np.linalg.solve(C, K).T).T
    A_eff = np.linalg.solve(C, np.linalg.solve(C, K_eff).T).T

    eig_bare = np.maximum(np.linalg.eigvalsh(0.5 * (A_bare + A_bare.T)), 0.0)
    eig_eff = np.maximum(np.linalg.eigvalsh(0.5 * (A_eff + A_eff.T)), 0.0)

    sigmas, P_bare, Ds_bare = spectral_dimension(
        eig_bare, os.path.join(args.out, "ds_bare.csv")
    )
    _, P_eff, Ds_eff = spectral_dimension(
        eig_eff, os.path.join(args.out, "ds_effective.csv")
    )

    comp_path = os.path.join(args.out, "ds_comparison.csv")
    with open(comp_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sigma", "P_bare", "Ds_bare", "P_eff", "Ds_eff", "delta_Ds"])
        for s, pb, db, pe, de in zip(sigmas, P_bare, Ds_bare, P_eff, Ds_eff):
            w.writerow([s, pb, db, pe, de, de - db])

    meta = {
        "L": args.L,
        "m2": args.m2,
        "lambda": args.lam,
        "xi": args.xi,
        "phi_rms": args.phi_rms,
        "mean_shift": float(np.mean(shift)),
        "max_Ds_bare": float(np.max(Ds_bare)),
        "max_Ds_eff": float(np.max(Ds_eff)),
        "peak_delta_Ds": float(np.max(np.abs(Ds_eff - Ds_bare))),
    }
    with open(os.path.join(args.out, "effective_ds_summary.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
