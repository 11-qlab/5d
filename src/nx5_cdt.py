"""5D CDT: Metropolis over (2,5)/(5,2) Pachner moves with volume fixing.

Action per configuration:
    S = -kappa0*N0 + kappa5*N5 + Delta*N4 + gamma*(N5 - V0)^2
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from nx5_geometry import freudenthal_triangulation
from nx5_pachner import (
    apply_move,
    build_lookups,
    do_2_5,
    do_5_2,
    find_2_5_candidate,
    find_5_2_candidate,
    update_lookups_incremental,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", type=int, default=3)
    ap.add_argument("--kappa0", type=float, default=2.0)
    ap.add_argument("--kappa5", type=float, default=0.5)
    ap.add_argument("--Delta", type=float, default=0.1)
    ap.add_argument("--gamma", type=float, default=0.01, help="volume-fixing strength")
    ap.add_argument("--V0", type=float, default=None, help="volume target (default Freudenthal N5)")
    ap.add_argument("--moves-per-sweep", type=int, default=20)
    ap.add_argument("--burnin", type=int, default=50)
    ap.add_argument("--sweeps", type=int, default=200)
    ap.add_argument("--measure-every", type=int, default=10)
    ap.add_argument("--seed", type=int, default=525)
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    print(f"[1/5] Building Freudenthal geometry L={args.L}...", flush=True)
    _, simplices_arr = freudenthal_triangulation(args.L)
    simplices = [np.array(s, dtype=np.int64) for s in simplices_arr]
    N5_init = len(simplices)
    N0_init = args.L ** 5
    V0 = args.V0 if args.V0 is not None else float(N5_init)
    print(f"       N0={N0_init}  N5={N5_init}  V0={V0}", flush=True)

    print("[2/5] Building face/pair lookups...", flush=True)
    t0 = time.time()
    face_to_simplices, pair_to_simplices = build_lookups(simplices)
    print(
        f"       lookups built in {time.time() - t0:.2f}s "
        f"({len(face_to_simplices)} faces, {len(pair_to_simplices)} pairs)",
        flush=True,
    )

    print("[3/5] Running Metropolis on Pachner moves...", flush=True)
    samples = []
    acc_25 = acc_52 = att_25 = att_52 = 0
    t_start = time.time()

    total_sweeps = args.burnin + args.sweeps
    log_every = max(1, total_sweeps // 10)

    for sweep in range(total_sweeps):
        do_measure = (sweep >= args.burnin) and ((sweep - args.burnin) % args.measure_every == 0)

        for _ in range(args.moves_per_sweep):
            N5 = len(simplices)
            if rng.random() < 0.5:
                att_25 += 1
                cand = find_2_5_candidate(simplices, face_to_simplices, rng)
                if cand is None:
                    continue
                i, j, face = cand
                new_simplices, removed = do_2_5(simplices, i, j, face)
                if new_simplices is None:
                    continue
                dN5, dN4 = +3, +9
            else:
                att_52 += 1
                cand = find_5_2_candidate(simplices, pair_to_simplices, rng)
                if cand is None:
                    continue
                indices, va, vb, S5 = cand
                new_simplices, removed = do_5_2(simplices, indices, va, vb, S5)
                if new_simplices is None:
                    continue
                dN5, dN4 = -3, -9

            dS = args.kappa5 * dN5 + args.Delta * dN4
            dS += args.gamma * (((N5 + dN5 - V0) ** 2) - ((N5 - V0) ** 2))

            if dS <= 0.0 or float(rng.random()) < math.exp(-min(dS, 700.0)):
                apply_move(simplices, removed, new_simplices)
                face_to_simplices, pair_to_simplices = update_lookups_incremental(
                    simplices,
                    face_to_simplices,
                    pair_to_simplices,
                    removed,
                    len(new_simplices),
                )
                if dN5 > 0:
                    acc_25 += 1
                else:
                    acc_52 += 1

        if do_measure:
            n4 = len(face_to_simplices)
            samples.append({"sweep": sweep, "N5": len(simplices), "N4": n4})

        if (sweep + 1) % log_every == 0:
            print(
                f"       sweep {sweep + 1}/{total_sweeps} "
                f"N5={len(simplices)} acc25={acc_25} acc52={acc_52}",
                flush=True,
            )

    elapsed = time.time() - t_start

    print("[4/5] Computing summary...", flush=True)
    N5s = np.array([s["N5"] for s in samples], dtype=float) if samples else np.array([float(len(simplices))])
    N4s = np.array([s["N4"] for s in samples], dtype=float) if samples else np.array([float(len(face_to_simplices))])
    std_n5 = float(N5s.std(ddof=1)) if len(N5s) > 1 else 0.0

    summary = {
        "L": args.L,
        "N0_init": N0_init,
        "V0": V0,
        "kappa0": args.kappa0,
        "kappa5": args.kappa5,
        "Delta": args.Delta,
        "gamma": args.gamma,
        "moves_per_sweep": args.moves_per_sweep,
        "burnin": args.burnin,
        "production_sweeps": args.sweeps,
        "samples": len(samples),
        "mean_N5": float(N5s.mean()),
        "std_N5": std_n5,
        "min_N5": float(N5s.min()),
        "max_N5": float(N5s.max()),
        "mean_N4": float(N4s.mean()),
        "N4_over_N5": float(N4s.mean() / max(N5s.mean(), 1e-9)),
        "attempts_2_5": att_25,
        "attempts_5_2": att_52,
        "accepted_2_5": acc_25,
        "accepted_5_2": acc_52,
        "accept_2_5": acc_25 / max(att_25, 1),
        "accept_5_2": acc_52 / max(att_52, 1),
        "wall_seconds": round(elapsed, 2),
        "seed": args.seed,
        "status": ("DYNAMICAL" if std_n5 > 0.5 else "FROZEN"),
    }

    print("[5/5] Saving...", flush=True)
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(args.out, "trajectory.csv"), "w") as f:
        f.write("sweep,N5,N4\n")
        for s in samples:
            f.write(f"{s['sweep']},{s['N5']},{s['N4']}\n")

    print(json.dumps(summary, indent=2), flush=True)
    print("CDT EXPERIMENT COMPLETE", flush=True)


if __name__ == "__main__":
    main()
