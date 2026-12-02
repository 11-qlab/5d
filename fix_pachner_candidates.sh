#!/usr/bin/env bash
set -euo pipefail

python3 - << 'PY'
path = "nx5_coupled_engine.py"
with open(path, "r") as f:
    src = f.read()

start_marker = "def pachner_geometry_sweep("
end_marker = "def write_csv("
i0 = src.index(start_marker)
i1 = src.index(end_marker)

new_fn = '''def pachner_geometry_sweep(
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
    Dynamical local star-split (2->5) and star-collapse (5->2) geometry moves
    on the 5D simplicial complex with periodic unwrapping and Metropolis acceptance.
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
        n_s = len(simplices)
        if n_s < 2:
            break

        do_25 = (rng.random() < p_move25)

        if do_25:
            try_25 += 1
            s1_idx = int(rng.integers(0, n_s))
            s1 = simplices[s1_idx]
            s1_set = set(s1)

            # Find another simplex sharing at least 3 vertices with s1
            overlapping = [
                idx for idx, s_cand in enumerate(simplices)
                if idx != s1_idx and len(s1_set.intersection(s_cand)) >= 3
            ]
            if not overlapping:
                # Fallback: pick any distinct simplex
                s2_idx = int(rng.integers(0, n_s - 1))
                if s2_idx >= s1_idx:
                    s2_idx += 1
            else:
                s2_idx = overlapping[int(rng.integers(0, len(overlapping)))]

            s2 = simplices[s2_idx]
            union_verts = sorted(set(s1).union(s2))
            if len(union_verts) < DIM + 1:
                continue

            unwrapped_u = unwrap_simplex_coords(vertices[union_verts], L)
            base_coord = np.mean(unwrapped_u, axis=0)
            pert = rng.normal(0.0, 0.04, size=DIM)
            new_coord = base_coord + pert
            if L is not None and L > 0:
                new_coord = new_coord % float(L)

            new_v_idx = vertices.shape[0]
            new_vertices = np.vstack((vertices, new_coord[None, :]))
            new_phi = np.append(phi, float(np.mean(phi[union_verts])))

            # Build 5 valid 6-vertex simplices around new_v_idx using subsets of union_verts
            replacement_5 = []
            valid_vols = True
            for k in range(5):
                # Rotate a 5-vertex window from union_verts + new_v_idx
                rot = union_verts[k:] + union_verts[:k]
                cand_s = tuple(sorted([new_v_idx] + rot[:DIM]))
                if len(set(cand_s)) != DIM + 1:
                    valid_vols = False
                    break
                lk, lm, vol = simplex_local_matrices_from_coords(new_vertices[list(cand_s)], L=L)
                if lk is None or vol <= 1e-11:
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
                _ = geometry_tests(new_K, new_M)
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
                acc_25 += 1

        else:
            stars = _find_degree5_stars(simplices, vertices.shape[0])
            if not stars:
                continue
            try_52 += 1

            hub_v, s_list, outer6 = stars[int(rng.integers(0, len(stars)))]
            s_set = set(s_list)
            if len(outer6) < DIM + 1:
                continue

            s_new_a = tuple(sorted(outer6[: DIM + 1]))
            s_new_b = tuple(sorted(outer6[-DIM - 1:]))
            if s_new_a == s_new_b:
                s_new_b = tuple(sorted([outer6[-1]] + outer6[:DIM]))

            lk_a, _, vol_a = simplex_local_matrices_from_coords(vertices[list(s_new_a)], L=L)
            lk_b, _, vol_b = simplex_local_matrices_from_coords(vertices[list(s_new_b)], L=L)
            if lk_a is None or lk_b is None or vol_a <= 1e-11 or vol_b <= 1e-11:
                continue

            remaining = [s for idx, s in enumerate(simplices) if idx not in s_set] + [s_new_a, s_new_b]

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
                _ = geometry_tests(new_K, new_M)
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


'''

src = src[:i0] + new_fn + src[i1:]
with open(path, "w") as f:
    f.write(src)
print("Patched pachner_geometry_sweep candidate selection.")
PY
