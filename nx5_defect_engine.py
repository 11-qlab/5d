#!/usr/bin/env python3

import argparse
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
    total_action,
    write_csv,
)


def pinning_field(vertices, center, width):
    diffs = vertices - center[None, :]
    r2 = np.sum(diffs * diffs, axis=1)
    return np.exp(-0.5 * r2 / max(1e-8, width * width))


def defect_scalar_sweep(phi, K, M, R_local, weights, h_pin, pin_strength, m2, lam, xi, step, rng):
    n = len(phi)
    Kphi = K @ phi
    Mphi = M @ phi
    accepted = 0

    for i in rng.permutation(n):
        old_v = phi[i]
        new_v = old_v + rng.uniform(-step, step)
        d = new_v - old_v

        dkin = d * Kphi[i] + 0.5 * d * d * K[i, i]
        dmass = m2 * (d * Mphi[i] + 0.5 * d * d * M[i, i])
        dquart = (lam / 24.0) * weights[i] * ((new_v ** 4) - (old_v ** 4))
        dcurv = 0.5 * xi * weights[i] * R_local[i] * ((new_v ** 2) - (old_v ** 2))
        dpin = -pin_strength * weights[i] * h_pin[i] * d

        dS = float(dkin + dmass + dquart + dcurv + dpin)
        if dS <= 0.0 or rng.random() < math.exp(-min(dS, 700.0)):
            phi[i] = new_v
            Kphi += d * K[:, i]
            Mphi += d * M[:, i]
            accepted += 1

    return accepted / max(1, n), Kphi, Mphi


def inverse_participation_ratio(phi2):
    total = float(np.sum(phi2))
    if total <= 1e-18:
        return 0.0
    p = phi2 / total
    return float(np.sum(p * p))


def run_defect(args):
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    vertices, simplices, _ = build_initial_complex(args.L, jitter=args.jitter, rng=rng)
    K, M, _ = assemble_fem_matrices(vertices, simplices)
    weights = np.sum(M, axis=1)
    R_local, _ = local_curvature_proxy(vertices, simplices, weights)
    _ = geometry_tests(K, M)

    center = np.full(DIM, 0.5 * (args.L - 1), dtype=np.float64)
    n5_target = args.n5_target if args.n5_target is not None else len(simplices)

    phi = rng.normal(0.0, 0.1, size=vertices.shape[0])
    records = []

    total_sweeps = args.burnin + args.sweeps
    for sweep in range(total_sweeps):
        h_pin = pinning_field(vertices, center, args.pin_width)
        acc_phi, Kphi, Mphi = defect_scalar_sweep(
            phi, K, M, R_local, weights, h_pin, args.pin_strength,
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
            h_pin_now = pinning_field(vertices, center, args.pin_width)
            phi2_vec = phi ** 2
            ipr = inverse_participation_ratio(phi2_vec)

            core_mask = h_pin_now >= 0.5
            bulk_mask = ~core_mask
            core_curv = float(np.mean(R_local[core_mask])) if np.any(core_mask) else float(np.mean(R_local))
            bulk_curv = float(np.mean(R_local[bulk_mask])) if np.any(bulk_mask) else float(np.mean(R_local))
            core_phi2 = float(np.mean(phi2_vec[core_mask])) if np.any(core_mask) else float(np.mean(phi2_vec))

            s_tot, _, _ = total_action(
                phi, Kphi, Mphi, R_local, weights, len(simplices),
                args.m2, args.lam, args.xi, args.kappa5, args.gamma_vol, n5_target
            )

            records.append([
                prod_step,
                len(simplices),
                s_tot,
                ipr,
                core_phi2,
                core_curv - bulk_curv,
                acc_phi,
                geom_stats["acc_25"],
                geom_stats["acc_52"],
            ])

    write_csv(
        os.path.join(args.out, "defect_observables.csv"),
        records,
        [
            "sweep", "n5", "action_total", "ipr_phi2", "core_phi2",
            "core_minus_bulk_curv", "acc_scalar", "acc_25", "acc_52"
        ],
    )

    iprs = np.asarray([r[3] for r in records], dtype=np.float64) if records else np.array([])
    shifts = np.asarray([r[5] for r in records], dtype=np.float64) if records else np.array([])

    summary = {
        "dimension": DIM,
        "geometry": "defect_pinned_pachner_5D",
        "L": args.L,
        "pin_strength": args.pin_strength,
        "pin_width": args.pin_width,
        "m2": args.m2,
        "lambda": args.lam,
        "xi": args.xi,
        "samples": len(records),
        "mean_ipr_phi2": float(np.mean(iprs)) if len(iprs) else None,
        "baseline_uniform_ipr": float(1.0 / max(1, vertices.shape[0])),
        "mean_core_minus_bulk_curv": float(np.mean(shifts)) if len(shifts) else None,
        "seed": args.seed,
    }

    with open(os.path.join(args.out, "defect_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--L", type=int, default=3)
    parser.add_argument("--jitter", type=float, default=0.02)
    parser.add_argument("--pin-strength", type=float, default=0.8)
    parser.add_argument("--pin-width", type=float, default=0.85)
    parser.add_argument("--m2", type=float, default=-0.5)
    parser.add_argument("--lam", type=float, default=0.25)
    parser.add_argument("--xi", type=float, default=0.40)
    parser.add_argument("--kappa5", type=float, default=0.01)
    parser.add_argument("--gamma-vol", type=float, default=0.08)
    parser.add_argument("--n5-target", type=int, default=None)
    parser.add_argument("--step", type=float, default=0.55)
    parser.add_argument("--p-move25", type=float, default=0.5)
    parser.add_argument("--geom-attempts", type=int, default=14)
    parser.add_argument("--burnin", type=int, default=120)
    parser.add_argument("--sweeps", type=int, default=350)
    parser.add_argument("--measure-every", type=int, default=5)
    parser.add_argument("--seed", type=int, default=521)
    parser.add_argument("--out", default="results/exp20_defect_pinning")
    args = parser.parse_args()
    run_defect(args)


if __name__ == "__main__":
    main()
