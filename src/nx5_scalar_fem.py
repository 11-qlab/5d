#!/usr/bin/env python3

import argparse
import csv
import itertools
import json
import math
import os
import time

import numpy as np

DIM = 5


def build_geometry(L):
    """
    Periodic flat 5D torus triangulated using the
    Freudenthal decomposition of each hypercube.

    This is a fixed Euclidean simplicial geometry,
    not a dynamical CDT ensemble.
    """
    if L < 3:
        raise ValueError("Use L >= 3 to avoid degenerate periodic simplices.")

    n = L ** DIM
    K = np.zeros((n, n), dtype=np.float64)
    M = np.zeros((n, n), dtype=np.float64)

    perms = list(itertools.permutations(range(DIM)))
    origins = itertools.product(range(L), repeat=DIM)

    eye = np.eye(DIM + 1)
    ones = np.ones((DIM + 1, DIM + 1))

    simplex_count = 0

    for origin in origins:
        origin = np.asarray(origin, dtype=int)

        for perm in perms:
            coords = [origin.copy()]
            current = origin.copy()

            for axis in perm:
                current = current.copy()
                current[axis] += 1
                coords.append(current.copy())

            coords = np.asarray(coords, dtype=int) % L

            ids = [
                np.ravel_multi_index(tuple(c), (L,) * DIM)
                for c in coords
            ]

            if len(set(ids)) != DIM + 1:
                raise RuntimeError("Degenerate simplex encountered.")

            X = np.asarray(
                [coords[i] - coords[0] for i in range(1, DIM + 1)],
                dtype=np.float64
            )

            # The local simplex coordinates are represented
            # in the unwrapped unit hypercube.
            X = np.asarray(
                [np.asarray([
                    1.0 if perm.index(axis) < i else 0.0
                    for axis in range(DIM)
                ]) for i in range(1, DIM + 1)],
                dtype=np.float64
            )

            invX = np.linalg.inv(X)

            # Gradients of the six linear barycentric basis functions.
            grads = np.vstack((-np.sum(invX, axis=1), invX.T))

            volume = abs(np.linalg.det(X)) / math.factorial(DIM)

            local_K = volume * (grads @ grads.T)

            # Consistent FEM mass matrix:
            # integral(N_i N_j) = V*(1+delta_ij)/((d+1)(d+2))
            local_M = volume * (ones + eye) / (
                (DIM + 1) * (DIM + 2)
            )

            ix = np.ix_(ids, ids)
            K[ix] += local_K
            M[ix] += local_M

            simplex_count += 1

    # Remove round-off asymmetry.
    K = 0.5 * (K + K.T)
    M = 0.5 * (M + M.T)

    return K, M, simplex_count


def geometry_tests(K, M):
    n = K.shape[0]

    ksym = np.max(np.abs(K - K.T))
    msym = np.max(np.abs(M - M.T))

    constant_error = np.max(np.abs(K @ np.ones(n)))

    if ksym > 1e-10:
        raise RuntimeError("Stiffness matrix is not symmetric.")

    if msym > 1e-10:
        raise RuntimeError("Mass matrix is not symmetric.")

    if constant_error > 1e-9:
        raise RuntimeError("Constant field is not a kinetic zero mode.")

    mass_min = np.linalg.eigvalsh(M)[0]

    if mass_min <= 0:
        raise RuntimeError("FEM mass matrix is not positive definite.")

    return {
        "K_symmetry_error": float(ksym),
        "M_symmetry_error": float(msym),
        "constant_mode_error": float(constant_error),
        "minimum_mass_eigenvalue": float(mass_min),
        "status": "PASS"
    }


def generalized_spectrum(K, M):
    """
    Solve K v = lambda M v using a Cholesky transformation.
    """
    C = np.linalg.cholesky(M)

    left = np.linalg.solve(C, K)
    A = np.linalg.solve(C, left.T).T

    A = 0.5 * (A + A.T)

    eigenvalues = np.linalg.eigvalsh(A)
    eigenvalues[np.abs(eigenvalues) < 1e-10] = 0.0

    if np.min(eigenvalues) < -1e-8:
        raise RuntimeError("Negative Laplacian eigenvalue detected.")

    return np.maximum(eigenvalues, 0.0)


def spectral_dimension(eigenvalues, output_file):
    """
    Heat trace:
        P(sigma) = Tr(exp(-sigma Delta))/N

    Spectral dimension:
        Ds = -2 d(log P)/d(log sigma)
    """
    sigmas = np.logspace(-3, 2, 100)

    P = np.asarray([
        np.mean(np.exp(-s * eigenvalues))
        for s in sigmas
    ])

    Ds = -2.0 * np.gradient(
        np.log(P),
        np.log(sigmas)
    )

    with open(output_file, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sigma", "return_probability", "spectral_dimension"])

        for s, p, d in zip(sigmas, P, Ds):
            w.writerow([s, p, d])

    return sigmas, P, Ds


def action(phi, Kphi, Mphi, K, M, weights, m2, lam):
    kinetic = 0.5 * np.dot(phi, Kphi)
    mass = 0.5 * m2 * np.dot(phi, Mphi)
    quartic = (lam / 24.0) * np.sum(weights * phi ** 4)

    return float(kinetic + mass + quartic)


def local_delta(i, new_value, phi, Kphi, Mphi,
                K, M, weights, m2, lam):

    old = phi[i]
    delta = new_value - old

    dkin = (
        delta * Kphi[i]
        + 0.5 * delta * delta * K[i, i]
    )

    dmass = m2 * (
        delta * Mphi[i]
        + 0.5 * delta * delta * M[i, i]
    )

    dquartic = (lam / 24.0) * weights[i] * (
        new_value ** 4 - old ** 4
    )

    return float(dkin + dmass + dquartic)


def metropolis(phi, K, M, m2, lam, step, rng):
    """
    Random permutation sweep with symmetric local proposals.
    """
    n = len(phi)

    Kphi = K @ phi
    Mphi = M @ phi

    weights = np.sum(M, axis=1)

    accepted = 0

    for i in rng.permutation(n):
        proposal = phi[i] + rng.uniform(-step, step)

        delta = local_delta(
            i, proposal, phi, Kphi, Mphi,
            K, M, weights, m2, lam
        )

        if delta <= 0 or rng.random() < np.exp(-delta):
            change = proposal - phi[i]

            phi[i] = proposal
            Kphi += change * K[:, i]
            Mphi += change * M[:, i]

            accepted += 1

    return accepted / n, Kphi, Mphi, weights


def correlations(phi, L):
    """
    Translation-averaged scalar correlation function
    grouped by squared periodic lattice distance.
    """
    field = phi.reshape((L,) * DIM)

    fft = np.fft.fftn(field)
    corr = np.fft.ifftn(np.abs(fft) ** 2).real / phi.size

    groups = {}

    for offset in itertools.product(range(L), repeat=DIM):
        r2 = sum(min(x, L - x) ** 2 for x in offset)
        groups.setdefault(r2, []).append(corr[offset])

    return {
        r2: float(np.mean(values))
        for r2, values in groups.items()
    }


def write_csv(path, rows, header):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def run(args):
    os.makedirs(args.out, exist_ok=True)

    rng = np.random.default_rng(args.seed)

    print("[1/5] Building periodic 5D simplicial geometry...")
    K, M, nsimplex = build_geometry(args.L)

    n = K.shape[0]

    print("[2/5] Validating FEM matrices...")
    tests = geometry_tests(K, M)

    with open(os.path.join(args.out, "geometry_tests.json"), "w") as f:
        json.dump(tests, f, indent=2)

    print(json.dumps(tests, indent=2))

    print("[3/5] Computing generalized Laplacian spectrum...")

    if n <= 100000 and not args.skip_spectrum:
        eig = generalized_spectrum(K, M)

        spectral_dimension(
            eig,
            os.path.join(args.out, "spectral_dimension.csv")
        )

        np.savetxt(
            os.path.join(args.out, "eigenvalues.csv"),
            eig,
            delimiter=","
        )
    else:
        print("Spectrum skipped: matrix too large or --skip-spectrum used.")

    print("[4/5] Running scalar-field Monte Carlo...")

    phi = rng.normal(0.0, 0.1, size=n)

    weights = np.sum(M, axis=1)

    records = []
    corr_sum = {}

    total_sweeps = args.burnin + args.sweeps

    for sweep in range(total_sweeps):
        acceptance, Kphi, Mphi, weights = metropolis(
            phi, K, M, args.m2, args.lam, args.step, rng
        )

        if sweep < args.burnin:
            if (sweep + 1) % 10 == 0:
                print(
                    f"burn-in {sweep + 1}/{args.burnin} "
                    f"acceptance={acceptance:.3f}"
                )
            continue

        production_step = sweep - args.burnin

        if production_step % args.measure_every == 0:
            Kphi = K @ phi
            Mphi = M @ phi

            S = action(
                phi, Kphi, Mphi, K, M,
                weights, args.m2, args.lam
            )

            magnetization = float(np.mean(phi))
            phi2 = float(np.mean(phi ** 2))
            phi4 = float(np.mean(phi ** 4))

            records.append([
                production_step,
                S,
                magnetization,
                phi2,
                phi4,
                acceptance
            ])

            c = correlations(phi, args.L)

            for r2, value in c.items():
                corr_sum[r2] = corr_sum.get(r2, 0.0) + value

            print(
                f"sample {len(records)} "
                f"S={S:.6f} "
                f"<phi2>={phi2:.6f} "
                f"accept={acceptance:.3f}"
            )

    print("[5/5] Saving experimental data...")

    write_csv(
        os.path.join(args.out, "observables.csv"),
        records,
        ["sweep", "action", "magnetization", "phi2",
         "phi4", "acceptance"]
    )

    corr_rows = []

    for r2 in sorted(corr_sum):
        corr_rows.append([
            r2,
            math.sqrt(r2),
            corr_sum[r2] / max(1, len(records))
        ])

    write_csv(
        os.path.join(args.out, "correlator.csv"),
        corr_rows,
        ["distance_squared", "distance", "correlation"]
    )

    mags = np.asarray([r[2] for r in records])
    m2s = np.asarray([r[3] for r in records])
    m4s = np.asarray([r[4] for r in records])

    summary = {
        "dimension": DIM,
        "geometry": "periodic_flat_Freudenthal_5D",
        "is_full_CDT": False,
        "L": args.L,
        "vertices": n,
        "simplices": nsimplex,
        "m2": args.m2,
        "lambda": args.lam,
        "burnin": args.burnin,
        "production_sweeps": args.sweeps,
        "samples": len(records),
        "mean_phi2": float(np.mean(m2s)) if len(m2s) else None,
        "mean_phi4": float(np.mean(m4s)) if len(m4s) else None,
        "mean_magnetization": float(np.mean(mags)) if len(mags) else None,
        "binder_cumulant": (
            float(1.0 - np.mean(mags ** 4) /
                  (3.0 * np.mean(mags ** 2) ** 2))
            if len(mags) and np.mean(mags ** 2) > 0 else None
        ),
        "mean_acceptance": (
            float(np.mean([r[5] for r in records]))
            if records else None
        ),
        "geometry_tests": tests,
        "seed": args.seed
    }

    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("\nEXPERIMENT COMPLETE")
    print(json.dumps(summary, indent=2))



def local_affine_patch_test():
    """
    Test exact reproduction of an affine field on every
    reference 5-simplex in the Freudenthal decomposition.

    For u(x)=c.x, the FEM energy must equal V*|c|^2.
    """
    c = np.array([0.25, -0.5, 0.75, -1.0, 1.25])
    max_error = 0.0

    for perm in itertools.permutations(range(DIM)):
        X = np.asarray([
            [
                1.0 if perm.index(axis) < i else 0.0
                for axis in range(DIM)
            ]
            for i in range(1, DIM + 1)
        ])

        invX = np.linalg.inv(X)

        grads = np.vstack((
            -np.sum(invX, axis=1),
            invX.T
        ))

        volume = abs(np.linalg.det(X)) / math.factorial(DIM)

        local_K = volume * (grads @ grads.T)

        coordinates = np.vstack((
            np.zeros(DIM),
            X
        ))

        phi = coordinates @ c

        numerical = float(phi @ local_K @ phi)
        expected = float(volume * np.dot(c, c))

        max_error = max(
            max_error,
            abs(numerical - expected)
        )

    if max_error > 1e-10:
        raise RuntimeError(
            f"Affine patch test failed: error={max_error}"
        )

    return max_error


def self_test():
    print("NX5 self-test")

    patch_error = local_affine_patch_test()

    print(
        "Affine patch maximum energy error:",
        patch_error
    )

    K, M, ns = build_geometry(3)

    result = geometry_tests(K, M)

    eig = generalized_spectrum(K, M)

    if abs(eig[0]) > 1e-8:
        raise RuntimeError("Expected one constant zero mode.")

    if np.sum(eig < 1e-8) != 1:
        raise RuntimeError("Unexpected number of zero modes.")

    print("Vertices:", 3 ** DIM)
    print("5-simplices:", ns)
    print("Minimum eigenvalue:", eig[0])
    print("Maximum eigenvalue:", eig[-1])
    print(json.dumps(result, indent=2))
    print("SELF-TEST PASSED")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--L", type=int, default=3)
    parser.add_argument("--m2", type=float, default=0.5)
    parser.add_argument("--lam", type=float, default=0.1)
    parser.add_argument("--step", type=float, default=0.5)
    parser.add_argument("--burnin", type=int, default=100)
    parser.add_argument("--sweeps", type=int, default=300)
    parser.add_argument("--measure-every", type=int, default=5)
    parser.add_argument("--seed", type=int, default=521)
    parser.add_argument("--out", default="results/run")
    parser.add_argument("--skip-spectrum", action="store_true")
    parser.add_argument("--self-test", action="store_true")

    args = parser.parse_args()

    if args.self_test:
        self_test()
    else:
        if args.m2 <= 0:
            raise ValueError("Use positive m2 for this initial experiment.")
        if args.lam < 0:
            raise ValueError("lambda must be nonnegative.")
        if args.step <= 0:
            raise ValueError("step must be positive.")
        if args.measure_every <= 0:
            raise ValueError("measure-every must be positive.")

        run(args)


if __name__ == "__main__":
    main()
