#!/usr/bin/env python3

import argparse
import csv
import json
import math
import os

import numpy as np

from nx5_coupled_engine import (
    DIM,
    assemble_fem_matrices,
    build_initial_complex,
    geometry_tests,
    local_curvature_proxy,
    pachner_geometry_sweep,
    scalar_sweep,
    total_action,
    write_csv,
)


def compute_slice_profile(vertices, simplices, n_slices):
    """
    Assign each 5-simplex to a time slice t in [0, n_slices-1) using
    the mean coordinate along axis 0 of its vertices.
    """
    counts = np.zeros(n_slices, dtype=np.float64)
    for s in simplices:
        mean_t = float(np.mean(vertices[list(s), 0]))
        t_idx = int(math.floor(mean_t)) % n_slices
        counts[t_idx] += 1.0

    total = float(np.sum(counts))
    if total <= 0.0:
        return counts, 0.0, 0.0

    probs = counts / total
    nonzero = probs[probs > 0.0]
    entropy = -float(np.sum(nonzero * np.log(nonzero)))
    max_entropy = math.log(max(1, n_slices))
    norm_entropy = entropy / max_entropy if max_entropy > 0.0 else 1.0
    # Anisotropy index: normalized variance across time slices
    anisotropy = float(n_slices * np.var(probs))
    return counts, norm_entropy, anisotropy


def run_foliation(args):
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    vertices, simplices, _ = build_initial_complex(args.L, jitter=args.jitter, rng=rng)
    K, M, _ = assemble_fem_matrices(vertices, simplices)
    weights = np.sum(M, axis=1)
    R_local, _ = local_curvature_proxy(vertices, simplices, weights)

    _ = geometry_tests(K, M)

    n_slices = args.slices if args.slices > 0 else args.L
    n5_target = args.n5_target if args.n5_target is not None else len(simplices)

    phi = rng.normal(0.0, 0.1, size=vertices.shape[0])
    records = []
    slice_rows = []

    total_sweeps = args.burnin + args.sweeps
    for sweep in range(total_sweeps):
        acc_phi, Kphi, Mphi = scalar_sweep(
            phi, K, M, R_local, weights,
            args.m2, args.lam, args.xi, args.step, rng
        )
        vertices, simplices, phi, K, M, weights, R_local, geom_stats = pachner_geometry_sweep(
            vertices, simplices, phi, K, M, R_local, weights,
            args.m2, args.lam, args.xi, args.kappa5, args.gamma_vol, n5_target,
            args.p_move25, args.geom_attempts, rng
        )

        if sweep < args.burnin:
            continue

        prod_step = sweep - args.burnin
        if prod_step % args.measure_every == 0:
            n5_now = len(simplices)
            s_tot, s_mat, s_geom = total_action(
                phi, Kphi, Mphi, R_local, weights, n5_now,
                args.m2, args.lam, args.xi, args.kappa5, args.gamma_vol, n5_target
            )
            counts, norm_ent, aniso = compute_slice_profile(vertices, simplices, n_slices)
            mag = float(np.mean(phi))
            phi2 = float(np.mean(phi ** 2))

            records.append([
                prod_step,
                vertices.shape[0],
                n5_now,
                s_tot,
                norm_ent,
                aniso,
                float(np.max(counts)),
                float(np.min(counts)),
                mag,
                phi2,
                geom_stats["acc_25"],
                geom_stats["acc_52"],
            ])

            row_s = [prod_step, n5_now] + [int(c) for c in counts]
            slice_rows.append(row_s)

    write_csv(
        os.path.join(args.out, "foliation_observables.csv"),
        records,
        [
            "sweep", "vertices", "n5", "action_total", "norm_slice_entropy",
            "slice_anisotropy", "max_slice_n5", "min_slice_n5",
            "magnetization", "phi2", "acc_25", "acc_52"
        ],
    )

    slice_header = ["sweep", "n5"] + [f"slice_{t}" for t in range(n_slices)]
    write_csv(os.path.join(args.out, "slice_profiles.csv"), slice_rows, slice_header)

    ents = np.asarray([r[4] for r in records], dtype=np.float64) if records else np.array([])
    anisos = np.asarray([r[5] for r in records], dtype=np.float64) if records else np.array([])
    n5s = np.asarray([r[2] for r in records], dtype=np.float64) if records else np.array([])

    summary = {
        "dimension": DIM,
        "geometry": "foliated_pachner_coupled_5D",
        "L": args.L,
        "n_slices": n_slices,
        "m2": args.m2,
        "lambda": args.lam,
        "xi": args.xi,
        "kappa5": args.kappa5,
        "gamma_vol": args.gamma_vol,
        "samples": len(records),
        "mean_n5": float(np.mean(n5s)) if len(n5s) else None,
        "std_n5": float(np.std(n5s)) if len(n5s) else None,
        "mean_norm_slice_entropy": float(np.mean(ents)) if len(ents) else None,
        "mean_slice_anisotropy": float(np.mean(anisos)) if len(anisos) else None,
        "max_slice_anisotropy": float(np.max(anisos)) if len(anisos) else None,
        "seed": args.seed,
    }

    with open(os.path.join(args.out, "foliation_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--L", type=int, default=3)
    parser.add_argument("--slices", type=int, default=0)
    parser.add_argument("--jitter", type=float, default=0.04)
    parser.add_argument("--m2", type=float, default=-0.5)
    parser.add_argument("--lam", type=float, default=0.25)
    parser.add_argument("--xi", type=float, default=0.25)
    parser.add_argument("--kappa5", type=float, default=0.01)
    parser.add_argument("--gamma-vol", type=float, default=0.06)
    parser.add_argument("--n5-target", type=int, default=None)
    parser.add_argument("--step", type=float, default=0.55)
    parser.add_argument("--p-move25", type=float, default=0.5)
    parser.add_argument("--geom-attempts", type=int, default=16)
    parser.add_argument("--burnin", type=int, default=120)
    parser.add_argument("--sweeps", type=int, default=400)
    parser.add_argument("--measure-every", type=int, default=5)
    parser.add_argument("--seed", type=int, default=521)
    parser.add_argument("--out", default="results/exp19_foliation")
    args = parser.parse_args()
    run_foliation(args)


if __name__ == "__main__":
    main()
