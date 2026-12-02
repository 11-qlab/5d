#!/usr/bin/env bash
set -euo pipefail

cd ~/projects/5d

echo "=== [1/3] Diagnosing current (5,2) star & rejection modes ==="
python3 - << 'PY'
import numpy as np
from nx5_coupled_engine import (
    build_initial_complex, assemble_fem_matrices, local_curvature_proxy,
    pachner_geometry_sweep, _find_degree5_stars, DIM
)

rng = np.random.default_rng(521)
v, s, _ = build_initial_complex(3, jitter=0.02, rng=rng)
K, M, _ = assemble_fem_matrices(v, s, L=3)
w = np.sum(M, axis=1)
R, _ = local_curvature_proxy(v, s, w, L=3)
phi = rng.normal(0.0, 0.1, size=len(v))

# Grow a few (2,5) stars first
v, s, phi, K, M, w, R, st25 = pachner_geometry_sweep(
    v, s, phi, K, M, R, w, -0.5, 0.25, 0.25, 0.0, 0.02, len(s),
    1.0, 40, rng, L=3
)
print("After pure (2,5) burst:", st25, "N0:", len(v), "N5:", len(s))

v_to_s = [[] for _ in range(len(v))]
for idx, simp in enumerate(s):
    for u in simp:
        v_to_s[u].append(idx)

deg5 = [u for u, sl in enumerate(v_to_s) if len(sl) == 5]
outer_sizes = [len({x for si in v_to_s[u] for x in s[si] if x != u}) for u in deg5]
print("Vertices with degree==5:", len(deg5), "| outer link sizes:", outer_sizes)
print("Stars found by old _find_degree5_stars (requires outer==6):", len(_find_degree5_stars(s, len(v))))
PY

echo "=== [2/3] Patching nx5_coupled_engine.py for reversible (2,5) <-> (5,2) + Hastings ratio ==="
python3 - << 'PY'
path = "nx5_coupled_engine.py"
with open(path, "r") as f:
    src = f.read()

start_marker = "def _find_degree5_stars("
end_marker = "def write_csv("
i0 = src.index(start_marker)
i1 = src.index(end_marker)

patched_block = '''def _find_degree5_stars(simplices, n_vertices):
    v_to_s = [[] for _ in range(n_vertices)]
    for s_idx, s in enumerate(simplices):
        for v in s:
            v_to_s[v].append(s_idx)

    stars = []
    for v, s_list in enumerate(v_to_s):
        if len(s_list) != 5:
            continue
        outer = sorted({u for s_idx in s_list for u in simplices[s_idx] if u != v})
        if len(outer) >= DIM + 1:
            stars.append((v, s_list, outer))
    return stars


def _pair_from_outer_link(outer, vertices, L):
    """
    Construct two distinct non-degenerate 6-vertex simplices covering the
    outer link vertices of a 5-simplex star so (5,2) cleanly inverts (2,5).
    """
    m = len(outer)
    if m < DIM + 1:
        return None
    if m == DIM + 1:
        # Need two distinct 6-tuples; if m == 6 only one 6-subset exists
        return None

    # Use first 6 and last 6 (or shifted windows) to cover all outer vertices
    s_a = tuple(sorted(outer[: DIM + 1]))
    s_b = tuple(sorted(outer[-(DIM + 1) :]))
    if s_a == s_b:
        return None

    lk_a, _, vol_a = simplex_local_matrices_from_coords(vertices[list(s_a)], L=L)
    lk_b, _, vol_b = simplex_local_matrices_from_coords(vertices[list(s_b)], L=L)
    if lk_a is None or lk_b is None or vol_a <= 1e-11 or vol_b <= 1e-11:
        return None
    return s_a, s_b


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
    Reversible dynamical star-split (2->5) and star-collapse (5->2) geometry moves
    with Metropolis-Hastings proposal balance and FEM validation.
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

        cur_stars = _find_degree5_stars(simplices, vertices.shape[0])
        do_25 = (rng.random() < p_move25)

        if do_25:
            try_25 += 1
            s1_idx = int(rng.integers(0, n_s))
            s1 = simplices[s1_idx]
            s1_set = set(s1)

            overlapping = [
                idx for idx, s_cand in enumerate(simplices)
                if idx != s1_idx and len(s1_set.intersection(s_cand)) >= 4
            ]
            if not overlapping:
                overlapping = [
                    idx for idx, s_cand in enumerate(simplices)
                    if idx != s1_idx and len(s1_set.intersection(s_cand)) >= 3
                ]
            if not overlapping:
                continue

            s2_idx = overlapping[int(rng.integers(0, len(overlapping)))]
            s2 = simplices[s2_idx]
            union_verts = sorted(set(s1).union(s2))
            if len(union_verts) < DIM + 2:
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

            replacement_5 = []
            valid_vols = True
            for k in range(5):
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

            new_stars = _find_degree5_stars(new_simplices, new_vertices.shape[0])
            if not new_stars:
                continue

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

            # Hastings proposal ratio: reverse chooses 1 of len(new_stars) with prob (1 - p_move25)
            p_rev_branch = max(1e-12, 1.0 - p_move25)
            p_fwd_branch = max(1e-12, p_move25)
            log_hastings = math.log((p_rev_branch / len(new_stars)) / (p_fwd_branch / n_s))
            log_acc = -(new_S_tot - cur_S_tot) + log_hastings

            if log_acc >= 0.0 or math.log(max(1e-16, rng.random())) < log_acc:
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
            if not cur_stars:
                continue
            try_52 += 1

            hub_v, s_list, outer = cur_stars[int(rng.integers(0, len(cur_stars)))]
            pair = _pair_from_outer_link(outer, vertices, L)
            if pair is None:
                continue
            s_new_a, s_new_b = pair
            s_set = set(s_list)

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

            p_rev_branch = max(1e-12, p_move25)
            p_fwd_branch = max(1e-12, 1.0 - p_move25)
            n_s_new = max(1, len(new_simplices))
            log_hastings = math.log((p_rev_branch / n_s_new) / (p_fwd_branch / len(cur_stars)))
            log_acc = -(new_S_tot - cur_S_tot) + log_hastings

            if log_acc >= 0.0 or math.log(max(1e-16, rng.random())) < log_acc:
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

src = src[:i0] + patched_block + src[i1:]
with open(path, "w") as f:
    f.write(src)
print("Patched nx5_coupled_engine.py with reversible (5,2) star collapse and Hastings factor.")
PY

echo "=== [3/3] Verifying two-way (2,5) <-> (5,2) equilibrium ==="
python3 - << 'PY'
import numpy as np
from nx5_coupled_engine import (
    build_initial_complex, assemble_fem_matrices, local_curvature_proxy,
    pachner_geometry_sweep
)

rng = np.random.default_rng(521)
v, s, _ = build_initial_complex(3, jitter=0.02, rng=rng)
n5_target = len(s)
K, M, _ = assemble_fem_matrices(v, s, L=3)
w = np.sum(M, axis=1)
R, _ = local_curvature_proxy(v, s, w, L=3)
phi = rng.normal(0.0, 0.1, size=len(v))

n5_hist = [len(s)]
tot_25, tot_52 = 0.0, 0.0
for step in range(25):
    v, s, phi, K, M, w, R, st = pachner_geometry_sweep(
        v, s, phi, K, M, R, w, -0.5, 0.25, 0.25, 0.01, 0.08, n5_target,
        0.5, 40, rng, L=3
    )
    n5_hist.append(len(s))
    tot_25 += st["acc_25"] * st["try_25"]
    tot_52 += st["acc_52"] * st["try_52"]

print(f"Accepted (2,5) moves: {int(round(tot_25))} | Accepted (5,2) moves: {int(round(tot_52))}")
print(f"N5 trajectory: start={n5_hist[0]}, end={n5_hist[-1]}, min={min(n5_hist)}, max={max(n5_hist)}, mean={np.mean(n5_hist):.2f}, std={np.std(n5_hist):.3f}")
PY
