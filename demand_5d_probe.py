#!/usr/bin/env python3

import argparse
import json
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
from nx5_defect_engine import defect_scalar_sweep, inverse_participation_ratio, pinning_field
from nx5_foliation_engine import compute_slice_profile


def run_demand_probe(args):
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    vertices, simplices, _ = build_initial_complex(args.L, jitter=args.jitter, rng=rng)
    K, M, _ = assemble_fem_matrices(vertices, simplices)
    weights = np.sum(M, axis=1)
    R_local, _ = local_curvature_proxy(vertices, simplices, weights)
    geom_check = geometry_tests(K, M)

    n5_init = len(simplices)
    n5_target = args.n5_target if args.n5_target is not None else n5_init
    n_slices = args.slices if args.slices > 0 else args.L
    center = np.full(DIM, 0.5 * (args.L - 1), dtype=np.float64)

    phi = rng.normal(0.0, args.init_phi_std, size=vertices.shape[0])
    traj_rows = []

    prev_n5 = n5_init
    prev_phi2 = float(np.mean(phi ** 2))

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
            n5_now = len(simplices)
            phi2_now = float(np.mean(phi ** 2))
            mag_now = float(np.mean(phi))
            ipr_now = inverse_participation_ratio(phi ** 2)
            _, norm_ent, aniso = compute_slice_profile(vertices, simplices, n_slices)
            Kphi = K @ phi
            Mphi = M @ phi
            s_tot, s_mat, s_geom = total_action(
                phi, Kphi, Mphi, R_local, weights, n5_now,
                args.m2, args.lam, args.xi, args.kappa5, args.gamma_vol, n5_target
            )

            traj_rows.append([
                prod_step,
                vertices.shape[0],
                n5_now,
                n5_now - prev_n5,
                s_tot,
                s_mat,
                s_geom,
                mag_now,
                phi2_now,
                phi2_now - prev_phi2,
                ipr_now,
                norm_ent,
                aniso,
                acc_phi,
                geom_stats["acc_25"],
                geom_stats["acc_52"],
            ])

            prev_n5 = n5_now
            prev_phi2 = phi2_now

    write_csv(
        os.path.join(args.out, "demand_trajectory.csv"),
        traj_rows,
        [
            "sweep", "vertices", "n5", "delta_n5", "action_total",
            "action_matter", "action_geom", "magnetization", "phi2",
            "delta_phi2", "ipr_phi2", "norm_slice_entropy",
            "slice_anisotropy", "acc_scalar", "acc_25", "acc_52"
        ],
    )

    n5_arr = np.asarray([r[2] for r in traj_rows], dtype=np.float64) if traj_rows else np.array([])
    phi2_arr = np.asarray([r[8] for r in traj_rows], dtype=np.float64) if traj_rows else np.array([])
    mag_arr = np.asarray([r[7] for r in traj_rows], dtype=np.float64) if traj_rows else np.array([])
    aniso_arr = np.asarray([r[12] for r in traj_rows], dtype=np.float64) if traj_rows else np.array([])

    report = {
        "mode": "on_demand_5d_probe",
        "params": {
            "L": args.L,
            "m2": args.m2,
            "lam": args.lam,
            "xi": args.xi,
            "kappa5": args.kappa5,
            "gamma_vol": args.gamma_vol,
            "pin_strength": args.pin_strength,
            "slices": n_slices,
            "seed": args.seed,
        },
        "geometry_check": geom_check,
        "samples": len(traj_rows),
        "n5_init": n5_init,
        "n5_final": len(simplices),
        "mean_n5": float(np.mean(n5_arr)) if len(n5_arr) else None,
        "std_n5": float(np.std(n5_arr)) if len(n5_arr) else None,
        "mean_phi2": float(np.mean(phi2_arr)) if len(phi2_arr) else None,
        "abs_magnetization": float(np.mean(np.abs(mag_arr))) if len(mag_arr) else None,
        "mean_slice_anisotropy": float(np.mean(aniso_arr)) if len(aniso_arr) else None,
    }

    with open(os.path.join(args.out, "demand_report.json"), "w") as f:
        json.dump(report, f, indent=2)

    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--L", type=int, default=3)
    parser.add_argument("--slices", type=int, default=0)
    parser.add_argument("--jitter", type=float, default=0.02)
    parser.add_argument("--init-phi-std", type=float, default=0.15)
    parser.add_argument("--m2", type=float, default=-0.5)
    parser.add_argument("--lam", type=float, default=0.25)
    parser.add_argument("--xi", type=float, default=0.25)
    parser.add_argument("--kappa5", type=float, default=0.01)
    parser.add_argument("--gamma-vol", type=float, default=0.08)
    parser.add_argument("--n5-target", type=int, default=None)
    parser.add_argument("--pin-strength", type=float, default=0.0)
    parser.add_argument("--pin-width", type=float, default=0.85)
    parser.add_argument("--step", type=float, default=0.55)
    parser.add_argument("--p-move25", type=float, default=0.5)
    parser.add_argument("--geom-attempts", type=int, default=14)
    parser.add_argument("--burnin", type=int, default=100)
    parser.add_argument("--sweeps", type=int, default=300)
    parser.add_argument("--measure-every", type=int, default=5)
    parser.add_argument("--seed", type=int, default=521)
    parser.add_argument("--out", default="results/demand_probe")
    args = parser.parse_args()
    run_demand_probe(args)


if __name__ == "__main__":
    main()
