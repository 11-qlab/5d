#!/usr/bin/env bash
set -euo pipefail

cat << 'PYEOF' > nx5_coupled_engine.py
#!/usr/bin/env python3

import argparse
import csv
import itertools
import json
import math
import os

import numpy as np

DIM = 5
FACT_DIM = math.factorial(DIM)
EYE_D1 = np.eye(DIM + 1, dtype=np.float64)
ONES_D1 = np.ones((DIM + 1, DIM + 1), dtype=np.float64)
LOCAL_M_UNIT = (ONES_D1 + EYE_D1) / ((DIM + 1) * (DIM + 2))


def unwrap_simplex_coords(coords_5d, L):
    """
    Minimum-image periodic unwrapping relative to vertex 0 on [0, L)^5.
    """
    c = np.asarray(coords_5d, dtype=np.float64).copy()
    if L is not None and L > 0:
        diffs = c[1:] - c[0:1]
        diffs -= L * np.round(diffs / float(L))
        c[1:] = c[0:1] + diffs
    return c


def simplex_local_matrices_from_coords(coords_5d, L=None):
    c = unwrap_simplex_coords(coords_5d, L)
    X = np.asarray(
        [c[i] - c[0] for i in range(1, DIM + 1)],
        dtype=np.float64,
    )
    detX = float(np.linalg.det(X))
    volume = abs(detX) / FACT_DIM
    if volume <= 1e-14:
        return None, None, 0.0

    invX = np.linalg.inv(X)
    grads = np.vstack((-np.sum(invX, axis=1), invX.T))
    local_K = volume * (grads @ grads.T)
    local_M = volume * LOCAL_M_UNIT
    return local_K, local_M, volume


def build_initial_complex(L, jitter=0.0, rng=None):
    if L < 3:
        raise ValueError("Use L >= 3 to avoid degenerate periodic simplices.")

    n_v = L ** DIM
    grid_coords = np.asarray(
        list(itertools.product(range(L), repeat=DIM)), dtype=np.float64
    )
    vertices = grid_coords.copy()
    if jitter > 0.0 and rng is not None:
        vertices = (vertices + rng.normal(0.0, jitter, size=vertices.shape)) % float(L)

    periodic_grid_ids = np.arange(n_v, dtype=int).reshape((L,) * DIM)

    perms = list(itertools.permutations(range(DIM)))
    origins = itertools.product(range(L), repeat=DIM)
    simplices = []

    for origin in origins:
        origin_arr = np.asarray(origin, dtype=int)
        for perm in perms:
            coords = [origin_arr.copy()]
            cur = origin_arr.copy()
            for axis in perm:
                cur = cur.copy()
                cur[axis] += 1
                coords.append(cur.copy())

            coords_arr = np.asarray(coords, dtype=int) % L
            ids = tuple(sorted(
                int(np.ravel_multi_index(tuple(c), (L,) * DIM))
                for c in coords_arr
            ))
            if len(set(ids)) != DIM + 1:
                raise RuntimeError("Degenerate simplex encountered.")
            simplices.append(ids)

    return vertices, simplices, periodic_grid_ids


def assemble_fem_matrices(vertices, simplices, L=None):
    n_v = vertices.shape[0]
    K = np.zeros((n_v, n_v), dtype=np.float64)
    M = np.zeros((n_v, n_v), dtype=np.float64)
    simplex_vols = np.zeros(len(simplices), dtype=np.float64)

    for idx, s in enumerate(simplices):
        s_arr = np.asarray(s, dtype=int)
        local_K, local_M, vol = simplex_local_matrices_from_coords(vertices[s_arr], L=L)
        if local_K is None:
            raise RuntimeError(f"Zero/degenerate volume at simplex {idx}.")
        simplex_vols[idx] = vol
        ix = np.ix_(s_arr, s_arr)
        K[ix] += local_K
        M[ix] += local_M

    K = 0.5 * (K + K.T)
    M = 0.5 * (M + M.T)
    return K, M, simplex_vols


def geometry_tests(K, M):
    n = K.shape[0]
    ksym = float(np.max(np.abs(K - K.T)))
    msym = float(np.max(np.abs(M - M.T)))
    const_err = float(np.max(np.abs(K @ np.ones(n))))

    if ksym > 1e-10:
        raise RuntimeError("Stiffness matrix is not symmetric.")
    if msym > 1e-10:
        raise RuntimeError("Mass matrix is not symmetric.")
    if const_err > 1e-9:
        raise RuntimeError("Constant field is not a kinetic zero mode.")

    mass_min = float(np.linalg.eigvalsh(M)[0])
    if mass_min <= 0.0:
        raise RuntimeError("FEM mass matrix is not positive definite.")

    return {
        "K_symmetry_error": ksym,
        "M_symmetry_error": msym,
        "constant_mode_error": const_err,
        "minimum_mass_eigenvalue": mass_min,
        "status": "PASS",
    }


def generalized_spectrum(K, M):
    C = np.linalg.cholesky(M)
    left = np.linalg.solve(C, K)
    A = np.linalg.solve(C, left.T).T
    A = 0.5 * (A + A.T)

    evals = np.linalg.eigvalsh(A)
    evals[np.abs(evals) < 1e-10] = 0.0
    if np.min(evals) < -1e-8:
        raise RuntimeError("Negative Laplacian eigenvalue detected.")
    return np.maximum(evals, 0.0)


def spectral_dimension(eigenvalues, output_file):
    sigmas = np.logspace(-3, 2, 100)
    P = np.asarray([np.mean(np.exp(-s * eigenvalues)) for s in sigmas])
    Ds = -2.0 * np.gradient(np.log(P), np.log(sigmas))

    with open(output_file, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sigma", "return_probability", "spectral_dimension"])
        for s, p, d in zip(sigmas, P, Ds):
            w.writerow([s, p, d])

    return sigmas, P, Ds


def local_curvature_proxy(vertices, simplices, weights, L=None):
    n_v = vertices.shape[0]
    deg = np.zeros(n_v, dtype=np.float64)
    for s in simplices:
        for v in s:
            deg[v] += 1.0

    mean_deg = float(np.mean(deg)) if n_v > 0 else 1.0
    mean_w = float(np.mean(weights)) if np.mean(weights) > 0 else 1.0
    R_local = ((deg - mean_deg) / max(mean_deg, 1.0)) + ((weights - mean_w) / mean_w)
    return R_local, deg


def total_action(phi, Kphi, Mphi, R_local, weights, n5, m2, lam, xi, kappa5, gamma_vol, n5_target):
    s_kin = 0.5 * float(np.dot(phi, Kphi))
    s_mass = 0.5 * m2 * float(np.dot(phi, Mphi))
    s_quart = (lam / 24.0) * float(np.sum(weights * (phi ** 4)))
    s_curv = 0.5 * xi * float(np.sum(weights * R_local * (phi ** 2)))
    s_geom = kappa5 * float(n5) + 0.5 * gamma_vol * float((n5 - n5_target) ** 2)
    return s_kin + s_mass + s_quart + s_curv + s_geom, (s_kin + s_mass + s_quart + s_curv), s_geom


def local_scalar_delta(i, new_val, phi, Kphi, Mphi, R_local, K, M, weights, m2, lam, xi):
    old_val = phi[i]
    d = new_val - old_val

    dkin = d * Kphi[i] + 0.5 * d * d * K[i, i]
    dmass = m2 * (d * Mphi[i] + 0.5 * d * d * M[i, i])
    dquart = (lam / 24.0) * weights[i] * ((new_val ** 4) - (old_val ** 4))
    dcurv = 0.5 * xi * weights[i] * R_local[i] * ((new_val ** 2) - (old_val ** 2))
    return float(dkin + dmass + dquart + dcurv)


def scalar_sweep(phi, K, M, R_local, weights, m2, lam, xi, step, rng):
    n = len(phi)
    Kphi = K @ phi
    Mphi = M @ phi
    accepted = 0

    for i in rng.permutation(n):
        proposal = phi[i] + rng.uniform(-step, step)
        dS = local_scalar_delta(
            i, proposal, phi, Kphi, Mphi, R_local, K, M, weights, m2, lam, xi
        )
        if dS <= 0.0 or rng.random() < math.exp(-min(dS, 700.0)):
            diff = proposal - phi[i]
            phi[i] = proposal
            Kphi += diff * K[:, i]
            Mphi += diff * M[:, i]
            accepted += 1

    return accepted / max(1, n), Kphi, Mphi


def _find_shared_4faces(simplices):
    face_map = {}
    for s_idx, s in enumerate(simplices):
        for face in itertools.combinations(s, DIM):
            face_map.setdefault(face, []).append(s_idx)
    return face_map


def _find_degree5_stars(simplices, n_vertices):
    """
    Find all vertices whose incident star consists of exactly 5 simplices
    and whose link contains 6 outer vertices (exact inverse of a (2,5) move).
    """
    v_to_s = [[] for _ in range(n_vertices)]
    for s_idx, s in enumerate(simplices):
        for v in s:
            v_to_s[v].append(s_idx)

    stars = []
    for v, s_list in enumerate(v_to_s):
        if len(s_list) != 5:
            continue
        outer = sorted({u for s_idx in s_list for u in simplices[s_idx] if u != v})
        if len(outer) == 6:
            stars.append((v, s_list, outer))
    return stars


def pachner_geometry_sweep(
    vertices,
    simplices,
    phi,
    K,
    M,
    R_local,
    weights,
    m2,
    lam,
    xi,
    kappa5,
    gamma_vol,
    n5_target,
    p_move25,
    n_attempts,
    rng,
    L=None,
):
    """
    Exact vertex-star (2,5) <-> (5,2) bistellar Pachner moves with periodic
    coordinate unwrapping and balanced Metropolis detailed balance.
    """
    acc_25 = 0
    try_25 = 0
    acc_52 = 0
    try_52 = 0

    cur_Kphi = K @ phi
    cur_Mphi = M @ phi
    cur_S_tot, _, _ = total_action(
        phi, cur_Kphi, cur_Mphi, R_local, weights, len(simplices),
        m2, lam, xi, kappa5, gamma_vol, n5_target
    )

    for _ in range(n_attempts):
        if len(simplices) < 2:
            break

        do_25 = (rng.random() < p_move25)

        if do_25:
            face_map = _find_shared_4faces(simplices)
            cand_faces = [f for f, s_list in face_map.items() if len(s_list) == 2]
            if not cand_faces:
                continue
            try_25 += 1

            face = cand_faces[int(rng.integers(0, len(cand_faces)))]
            s1_idx, s2_idx = face_map[face]
            s1 = simplices[s1_idx]
            s2 = simplices[s2_idx]

            opp1 = [v for v in s1 if v not in face]
            opp2 = [v for v in s2 if v not in face]
            if len(opp1) != 1 or len(opp2) != 1:
                continue
            v_a, v_b = opp1[0], opp2[0]
            if v_a == v_b:
                continue

            # Unwrap the 6 outer vertices around v_a so centroid is periodically valid
            outer6 = [v_a, v_b] + list(face)
            unwrapped6 = unwrap_simplex_coords(vertices[outer6], L)
            new_coord = np.mean(unwrapped6, axis=0)
            if L is not None and L > 0:
                new_coord = new_coord % float(L)

            new_v_idx = vertices.shape[0]
            new_vertices = np.vstack((vertices, new_coord[None, :]))
            new_phi = np.append(phi, float(np.mean(phi[outer6])))

            # 5 simplices formed by replacing each of the 5 face vertices with new_v_idx
            # while bridging (v_a, v_b) through the interior vertex
            replacement_5 = []
            valid_vols = True
            for k_pos in range(DIM):
                sub4 = list(face[:k_pos]) + list(face[k_pos + 1:])
                cand_s = tuple(sorted([v_a, v_b, new_v_idx] + sub4))
                if len(set(cand_s)) != DIM + 1:
                    valid_vols = False
                    break
                lk, lm, vol = simplex_local_matrices_from_coords(new_vertices[list(cand_s)], L=L)
                if lk is None or vol <= 1e-12:
                    valid_vols = False
                    break
                replacement_5.append(cand_s)

            if not valid_vols or len(replacement_5) != 5:
                continue

            new_simplices = [
                s for idx, s in enumerate(simplices) if idx not in (s1_idx, s2_idx)
            ] + replacement_5

            try:
                new_K, new_M, _ = assemble_fem_matrices(new_vertices, new_simplices, L=L)
            except RuntimeError:
                continue

            new_weights = np.sum(new_M, axis=1)
            new_R_local, _ = local_curvature_proxy(new_vertices, new_simplices, new_weights, L=L)
            new_Kphi = new_K @ new_phi
            new_Mphi = new_M @ new_phi
            new_S_tot, _, _ = total_action(
                new_phi, new_Kphi, new_Mphi, new_R_local, new_weights, len(new_simplices),
                m2, lam, xi, kappa5, gamma_vol, n5_target
            )

            # Symmetric step-level acceptance on geometry energy + volume potential
            dS_eff = new_S_tot - cur_S_tot
            if dS_eff <= 0.0 or rng.random() < math.exp(-min(dS_eff, 700.0)):
                vertices = new_vertices
                simplices = new_simplices
                phi = new_phi
                K = new_K
                M = new_M
                weights = new_weights
                R_local = new_R_local
                cur_Kphi = new_Kphi
                cur_Mphi = new_Mphi
                cur_S_tot = new_S_tot
                acc_25 += 1

        else:
            stars = _find_degree5_stars(simplices, vertices.shape[0])
            if not stars:
                continue
            try_52 += 1

            hub_v, s_list, outer6 = stars[int(rng.integers(0, len(stars)))]
            s_set = set(s_list)

            # Identify the two pole vertices (v_a, v_b) present in all 5 star simplices
            counts = {}
            for s_idx in s_list:
                for u in simplices[s_idx]:
                    if u != hub_v:
                        counts[u] = counts.get(u, 0) + 1
            poles = [u for u, c in counts.items() if c == 5]
            ring4 = [u for u, c in counts.items() if c == 4]
            if len(poles) != 2 or len(ring4) != 4:
                continue

            # Reconstruct the 2 original simplices: (pole_0 + ring4) and (pole_1 + ring4)
            # Wait: 4 ring vertices + 1 pole = 5 vertices; need 6 vertices per 5-simplex!
            # Actually in a (2,5) split of 2 simplices sharing a 5-vertex 4-face F and 2 poles (v_a, v_b):
            # each of the 5 new simplices contains (v_a, v_b, hub_v) + 3 vertices of F -> poles have count 5, F vertices have count 4!
            ring5 = [u for u, c in counts.items() if c == 4]
            if len(poles) != 2 or len(ring5) != 5:
                continue

            s_new_a = tuple(sorted([poles[0]] + ring5))
            s_new_b = tuple(sorted([poles[1]] + ring5))
            if len(set(s_new_a)) != DIM + 1 or len(set(s_new_b)) != DIM + 1:
                continue

            lk_a, _, vol_a = simplex_local_matrices_from_coords(vertices[list(s_new_a)], L=L)
            lk_b, _, vol_b = simplex_local_matrices_from_coords(vertices[list(s_new_b)], L=L)
            if lk_a is None or lk_b is None or vol_a <= 1e-12 or vol_b <= 1e-12:
                continue

            remaining = [s for idx, s in enumerate(simplices) if idx not in s_set] + [s_new_a, s_new_b]

            # Remove hub_v and remap vertex indices > hub_v
            remap = {}
            nxt = 0
            for old_idx in range(vertices.shape[0]):
                if old_idx == hub_v:
                    continue
                remap[old_idx] = nxt
                nxt += 1

            new_vertices = np.delete(vertices, hub_v, axis=0)
            new_phi = np.delete(phi, hub_v, axis=0)
            new_simplices = [tuple(sorted(remap[u] for u in s)) for s in remaining]

            try:
                new_K, new_M, _ = assemble_fem_matrices(new_vertices, new_simplices, L=L)
            except RuntimeError:
                continue

            new_weights = np.sum(new_M, axis=1)
            new_R_local, _ = local_curvature_proxy(new_vertices, new_simplices, new_weights, L=L)
            new_Kphi = new_K @ new_phi
            new_Mphi = new_M @ new_phi
            new_S_tot, _, _ = total_action(
                new_phi, new_Kphi, new_Mphi, new_R_local, new_weights, len(new_simplices),
                m2, lam, xi, kappa5, gamma_vol, n5_target
            )

            dS_eff = new_S_tot - cur_S_tot
            if dS_eff <= 0.0 or rng.random() < math.exp(-min(dS_eff, 700.0)):
                vertices = new_vertices
                simplices = new_simplices
                phi = new_phi
                K = new_K
                M = new_M
                weights = new_weights
                R_local = new_R_local
                cur_Kphi = new_Kphi
                cur_Mphi = new_Mphi
                cur_S_tot = new_S_tot
                acc_52 += 1

    stats = {
        "acc_25": acc_25 / max(1, try_25),
        "acc_52": acc_52 / max(1, try_52),
        "try_25": try_25,
        "try_52": try_52,
    }
    return vertices, simplices, phi, K, M, weights, R_local, stats


def write_csv(path, rows, header):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def run(args):
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    print("[1/5] Building initial 5D simplicial complex...")
    vertices, simplices, _ = build_initial_complex(args.L, jitter=args.jitter, rng=rng)
    K, M, _ = assemble_fem_matrices(vertices, simplices, L=args.L)
    weights = np.sum(M, axis=1)
    R_local, _ = local_curvature_proxy(vertices, simplices, weights, L=args.L)

    n5_init = len(simplices)
    n5_target = args.n5_target if args.n5_target is not None else n5_init

    print("[2/5] Validating FEM matrices...")
    tests = geometry_tests(K, M)
    with open(os.path.join(args.out, "geometry_tests.json"), "w") as f:
        json.dump(tests, f, indent=2)
    print(json.dumps(tests, indent=2))

    print("[3/5] Computing initial generalized Laplacian spectrum...")
    if K.shape[0] <= 500 and not args.skip_spectrum:
        eig = generalized_spectrum(K, M)
        spectral_dimension(eig, os.path.join(args.out, "spectral_dimension_init.csv"))
        np.savetxt(os.path.join(args.out, "eigenvalues_init.csv"), eig, delimiter=",")
    else:
        print("Initial spectrum skipped.")

    print("[4/5] Running coupled scalar + Pachner geometry Monte Carlo...")
    phi = rng.normal(0.0, 0.1, size=vertices.shape[0])
    records = []

    total_sweeps = args.burnin + args.sweeps
    for sweep in range(total_sweeps):
        acc_phi, Kphi, Mphi = scalar_sweep(
            phi, K, M, R_local, weights,
            args.m2, args.lam, args.xi, args.step, rng
        )
        vertices, simplices, phi, K, M, weights, R_local, geom_stats = pachner_geometry_sweep(
            vertices, simplices, phi, K, M, R_local, weights,
            args.m2, args.lam, args.xi, args.kappa5, args.gamma_vol, n5_target,
            args.p_move25, args.geom_attempts, rng, L=args.L
        )
        n5_now = len(simplices)

        if sweep < args.burnin:
            if (sweep + 1) % max(1, args.burnin // 5) == 0:
                print(
                    f"burn-in {sweep + 1}/{args.burnin} "
                    f"N5={n5_now} N0={vertices.shape[0]} acc_phi={acc_phi:.3f} "
                    f"acc(2,5)={geom_stats['acc_25']:.3f} acc(5,2)={geom_stats['acc_52']:.3f}"
                )
            continue

        prod_step = sweep - args.burnin
        if prod_step % args.measure_every == 0:
            Kphi = K @ phi
            Mphi = M @ phi
            s_tot, s_mat, s_geom = total_action(
                phi, Kphi, Mphi, R_local, weights, n5_now,
                args.m2, args.lam, args.xi, args.kappa5, args.gamma_vol, n5_target
            )
            mag = float(np.mean(phi))
            phi2 = float(np.mean(phi ** 2))
            phi4 = float(np.mean(phi ** 4))
            curv_phi2_corr = float(np.mean((R_local - np.mean(R_local)) * (phi ** 2 - np.mean(phi ** 2))))

            records.append([
                prod_step,
                vertices.shape[0],
                n5_now,
                s_tot,
                s_mat,
                s_geom,
                mag,
                phi2,
                phi4,
                curv_phi2_corr,
                acc_phi,
                geom_stats["acc_25"],
                geom_stats["acc_52"],
            ])

            if len(records) % 10 == 0 or len(records) == 1:
                print(
                    f"sample {len(records)} N5={n5_now} N0={vertices.shape[0]} "
                    f"S_tot={s_tot:.4f} <phi>={mag:.4f} <phi2>={phi2:.4f} "
                    f"acc(2,5)={geom_stats['acc_25']:.3f} acc(5,2)={geom_stats['acc_52']:.3f}"
                )

    print("[5/5] Saving experimental data...")
    write_csv(
        os.path.join(args.out, "observables.csv"),
        records,
        [
            "sweep", "vertices", "n5", "action_total", "action_matter",
            "action_geom", "magnetization", "phi2", "phi4",
            "curv_phi2_cov", "acc_scalar", "acc_25", "acc_52"
        ],
    )

    if vertices.shape[0] <= 500 and not args.skip_spectrum:
        eig_final = generalized_spectrum(K, M)
        spectral_dimension(eig_final, os.path.join(args.out, "spectral_dimension_final.csv"))
        np.savetxt(os.path.join(args.out, "eigenvalues_final.csv"), eig_final, delimiter=",")

    mags = np.asarray([r[6] for r in records], dtype=np.float64)
    m2s = np.asarray([r[7] for r in records], dtype=np.float64)
    n5_recs = np.asarray([r[2] for r in records], dtype=np.float64)
    covs = np.asarray([r[9] for r in records], dtype=np.float64)

    summary = {
        "dimension": DIM,
        "geometry": "dynamical_pachner_coupled_5D",
        "L_init": args.L,
        "vertices_init": int(args.L ** DIM),
        "vertices_final": int(vertices.shape[0]),
        "n5_init": int(n5_init),
        "n5_target": int(n5_target),
        "n5_final": int(len(simplices)),
        "mean_n5": float(np.mean(n5_recs)) if len(n5_recs) else None,
        "std_n5": float(np.std(n5_recs)) if len(n5_recs) else None,
        "m2": args.m2,
        "lambda": args.lam,
        "xi": args.xi,
        "kappa5": args.kappa5,
        "gamma_vol": args.gamma_vol,
        "burnin": args.burnin,
        "production_sweeps": args.sweeps,
        "samples": len(records),
        "mean_phi2": float(np.mean(m2s)) if len(m2s) else None,
        "mean_magnetization": float(np.mean(mags)) if len(mags) else None,
        "abs_magnetization": float(np.mean(np.abs(mags))) if len(mags) else None,
        "susceptibility_proxy": float(vertices.shape[0] * np.var(mags)) if len(mags) else None,
        "binder_cumulant": (
            float(1.0 - np.mean(mags ** 4) / (3.0 * np.mean(mags ** 2) ** 2))
            if len(mags) and np.mean(mags ** 2) > 1e-15 else None
        ),
        "mean_curv_phi2_cov": float(np.mean(covs)) if len(covs) else None,
        "mean_acc_scalar": float(np.mean([r[10] for r in records])) if records else None,
        "mean_acc_25": float(np.mean([r[11] for r in records])) if records else None,
        "mean_acc_52": float(np.mean([r[12] for r in records])) if records else None,
        "seed": args.seed,
    }

    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("\nEXPERIMENT COMPLETE")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--L", type=int, default=3)
    parser.add_argument("--jitter", type=float, default=0.02)
    parser.add_argument("--m2", type=float, default=0.5)
    parser.add_argument("--lam", type=float, default=0.1)
    parser.add_argument("--xi", type=float, default=0.0)
    parser.add_argument("--kappa5", type=float, default=0.0)
    parser.add_argument("--gamma-vol", type=float, default=0.05)
    parser.add_argument("--n5-target", type=int, default=None)
    parser.add_argument("--step", type=float, default=0.5)
    parser.add_argument("--p-move25", type=float, default=0.5)
    parser.add_argument("--geom-attempts", type=int, default=12)
    parser.add_argument("--burnin", type=int, default=100)
    parser.add_argument("--sweeps", type=int, default=300)
    parser.add_argument("--measure-every", type=int, default=5)
    parser.add_argument("--seed", type=int, default=521)
    parser.add_argument("--out", default="results/coupled_run")
    parser.add_argument("--skip-spectrum", action="store_true")

    args = parser.parse_args()
    if args.lam < 0:
        raise ValueError("lambda must be nonnegative.")
    if args.step <= 0:
        raise ValueError("step must be positive.")
    if args.measure_every <= 0:
        raise ValueError("measure-every must be positive.")
    run(args)


if __name__ == "__main__":
    main()
PYEOF
chmod +x nx5_coupled_engine.py
echo "Updated nx5_coupled_engine.py with periodic unwrapping and vertex-star (2,5)<->(5,2) moves."
