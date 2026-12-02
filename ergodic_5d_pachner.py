#!/usr/bin/env python3
"""
Full 5D Pachner Move Engine for Simplicial Gravity + Backreacting Scalar Field.

In 5D (DIM = 5), each 5-simplex has 6 vertices. The Pachner move families are:
  - (1,6) <-> (6,1) : 1 simplex -> 6 simplices sharing 1 new interior/inserted vertex, and inverse
  - (2,5) <-> (5,2) : 2 simplices -> 5 simplices around a new vertex/axis, and inverse
  - (3,4) <-> (4,3) : 3 simplices sharing a common 3-face (4 vertices) -> 4 simplices around a new edge/chord, and inverse

Every move checks:
  1. Non-degenerate local P1 FEM simplex volume/matrices.
  2. Global P1 stiffness/mass assembly (K, M) and geometry_tests().
  3. Metropolis-Hastings reverse/forward proposal ratio for detailed balance.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from itertools import combinations
from typing import Dict, List, Optional, Tuple

import numpy as np

from nx5_coupled_engine import (
    DIM,
    assemble_fem_matrices,
    build_initial_complex,
    geometry_tests,
    local_curvature_proxy,
    simplex_local_matrices_from_coords,
    total_action,
    unwrap_simplex_coords,
)


def metropolis_scalar_sweep(
    phi: np.ndarray,
    K,
    M,
    R_local: np.ndarray,
    weights: np.ndarray,
    n5_now: int,
    m2: float,
    lam: float,
    xi: float,
    kappa5: float,
    gamma_vol: float,
    n5_target: int,
    step_scale: float = 0.15,
    n_steps: int = 20,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, float]:
    if rng is None:
        rng = np.random.default_rng()
    phi_cur = phi.copy()
    acc = 0
    total_tries = max(1, len(phi_cur) * max(1, n_steps))

    cur_s, _, _ = total_action(
        phi_cur, K @ phi_cur, M @ phi_cur, R_local, weights, n5_now,
        m2, lam, xi, kappa5, gamma_vol, n5_target
    )

    for _ in range(max(1, n_steps)):
        for i in range(len(phi_cur)):
            old_val = phi_cur[i]
            phi_cur[i] = old_val + float(rng.normal(0.0, step_scale))
            new_s, _, _ = total_action(
                phi_cur, K @ phi_cur, M @ phi_cur, R_local, weights, n5_now,
                m2, lam, xi, kappa5, gamma_vol, n5_target
            )
            dS = new_s - cur_s
            if dS <= 0.0 or math.log(max(1e-16, rng.random())) < -dS:
                cur_s = new_s
                acc += 1
            else:
                phi_cur[i] = old_val

    return phi_cur, acc / total_tries


def _build_vertex_to_simplices(simplices: List[Tuple[int, ...]], n_vertices: int) -> List[List[int]]:
    v_to_s: List[List[int]] = [[] for _ in range(n_vertices)]
    for s_idx, s in enumerate(simplices):
        for v in s:
            v_to_s[v].append(s_idx)
    return v_to_s


def _valid_simplex(coords: np.ndarray, L: Optional[float], min_vol: float = 1e-11) -> bool:
    lk, _, vol = simplex_local_matrices_from_coords(coords, L=L)
    return lk is not None and vol is not None and vol > min_vol


def _wrap_coord(coord: np.ndarray, L: Optional[float]) -> np.ndarray:
    if L is not None and L > 0:
        return np.mod(coord, float(L))
    return coord


def _find_degree6_stars(simplices: List[Tuple[int, ...]], n_vertices: int) -> List[Tuple[int, List[int], List[int]]]:
    """Candidates for (6,1): degree-6 vertices whose incident 6 simplices cover >= DIM+1 outer vertices."""
    v_to_s = _build_vertex_to_simplices(simplices, n_vertices)
    stars = []
    for v, s_list in enumerate(v_to_s):
        if len(s_list) == 6:
            outer = sorted({u for s_idx in s_list for u in simplices[s_idx] if u != v})
            if len(outer) >= DIM + 1:
                stars.append((v, s_list, outer))
    return stars


def _find_degree5_stars(simplices: List[Tuple[int, ...]], n_vertices: int) -> List[Tuple[int, List[int], List[int]]]:
    """Candidates for (5,2): degree-5 vertices whose incident 5 simplices cover >= DIM+2 outer vertices."""
    v_to_s = _build_vertex_to_simplices(simplices, n_vertices)
    stars = []
    for v, s_list in enumerate(v_to_s):
        if len(s_list) == 5:
            outer = sorted({u for s_idx in s_list for u in simplices[s_idx] if u != v})
            if len(outer) >= DIM + 2:
                stars.append((v, s_list, outer))
    return stars


def _find_34_bipyramids(simplices: List[Tuple[int, ...]]) -> List[Tuple[Tuple[int, ...], List[int], List[int]]]:
    """
    Find sets of 3 simplices sharing a common 4-vertex face (3-face in 5D).
    Each such triple has 4 shared vertices `shared4` and 6 remaining outer vertices `outer6`
    (2 per simplex). Splitting across 2 outer chords yields 4 simplices.
    """
    face_to_simplices: Dict[Tuple[int, ...], List[int]] = {}
    for s_idx, s in enumerate(simplices):
        for f4 in combinations(s, 4):
            face_to_simplices.setdefault(f4, []).append(s_idx)

    bipyramids = []
    for f4, s_indices in face_to_simplices.items():
        if len(s_indices) < 3:
            continue
        for tri in combinations(s_indices, 3):
            outer = sorted({u for idx in tri for u in simplices[idx] if u not in f4})
            if len(outer) >= 2:
                bipyramids.append((f4, list(tri), outer))
    return bipyramids


def _find_43_spines(simplices: List[Tuple[int, ...]], n_vertices: int) -> List[Tuple[int, int, List[int]]]:
    """
    Find edges (u, v) incident to at least 4 simplices whose link contains >= 4 vertices
    so 4 simplices sharing edge (u, v) can collapse into 3 simplices sharing a 4-vertex face.
    """
    edge_to_simplices: Dict[Tuple[int, int], List[int]] = {}
    for s_idx, s in enumerate(simplices):
        for a, b in combinations(s, 2):
            edge_to_simplices.setdefault((a, b), []).append(s_idx)

    spines = []
    for (a, b), s_indices in edge_to_simplices.items():
        if len(s_indices) < 4:
            continue
        for quad in combinations(s_indices, 4):
            link = sorted({u for idx in quad for u in simplices[idx] if u not in (a, b)})
            if len(link) >= 4:
                spines.append((a, b, list(quad)))
    return spines


def _propose_16(
    vertices: np.ndarray,
    simplices: List[Tuple[int, ...]],
    phi: np.ndarray,
    rng: np.random.Generator,
    L: Optional[float],
) -> Optional[Tuple[np.ndarray, List[Tuple[int, ...]], np.ndarray]]:
    n_s = len(simplices)
    if n_s == 0:
        return None
    s_idx = int(rng.integers(0, n_s))
    base_s = simplices[s_idx]
    verts_list = list(base_s)

    unwrapped = unwrap_simplex_coords(vertices[verts_list], L)
    centroid = np.mean(unwrapped, axis=0) + rng.normal(0.0, 0.02, size=DIM)
    new_coord = _wrap_coord(centroid, L)

    new_v = vertices.shape[0]
    new_vertices = np.vstack((vertices, new_coord[None, :]))
    new_phi = np.append(phi, float(np.mean(phi[verts_list])))

    # Replace 1 6-vertex simplex with 6 6-vertex simplices by substituting each vertex with `new_v`
    replacement_6: List[Tuple[int, ...]] = []
    for pos in range(DIM + 1):
        cand = tuple(sorted([new_v] + [verts_list[j] for j in range(DIM + 1) if j != pos]))
        if not _valid_simplex(new_vertices[list(cand)], L=L):
            return None
        replacement_6.append(cand)

    new_simplices = [s for idx, s in enumerate(simplices) if idx != s_idx] + replacement_6
    return new_vertices, new_simplices, new_phi


def _propose_61(
    vertices: np.ndarray,
    simplices: List[Tuple[int, ...]],
    phi: np.ndarray,
    stars6: List[Tuple[int, List[int], List[int]]],
    rng: np.random.Generator,
    L: Optional[float],
) -> Optional[Tuple[np.ndarray, List[Tuple[int, ...]], np.ndarray]]:
    if not stars6:
        return None
    hub_v, s_list, outer = stars6[int(rng.integers(0, len(stars6)))]
    if len(outer) < DIM + 1:
        return None

    # Choose 6 outer vertices forming a valid 5-simplex whose union with remaining outer vertices covers the star
    merged_6 = tuple(sorted(outer[: DIM + 1]))
    if not _valid_simplex(vertices[list(merged_6)], L=L):
        # Try shifting window along sorted outer vertices
        found = None
        for start in range(1, len(outer) - DIM):
            cand = tuple(sorted(outer[start : start + DIM + 1]))
            if _valid_simplex(vertices[list(cand)], L=L):
                found = cand
                break
        if found is None:
            return None
        merged_6 = found

    s_set = set(s_list)
    remaining = [s for idx, s in enumerate(simplices) if idx not in s_set] + [merged_6]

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
    return new_vertices, new_simplices, new_phi


def _propose_25(
    vertices: np.ndarray,
    simplices: List[Tuple[int, ...]],
    phi: np.ndarray,
    rng: np.random.Generator,
    L: Optional[float],
) -> Optional[Tuple[np.ndarray, List[Tuple[int, ...]], np.ndarray]]:
    n_s = len(simplices)
    if n_s < 2:
        return None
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
        return None

    s2_idx = overlapping[int(rng.integers(0, len(overlapping)))]
    s2 = simplices[s2_idx]
    union_verts = sorted(set(s1).union(s2))
    if len(union_verts) < DIM + 2:
        return None

    unwrapped_u = unwrap_simplex_coords(vertices[union_verts], L)
    new_coord = _wrap_coord(np.mean(unwrapped_u, axis=0) + rng.normal(0.0, 0.04, size=DIM), L)

    new_v_idx = vertices.shape[0]
    new_vertices = np.vstack((vertices, new_coord[None, :]))
    new_phi = np.append(phi, float(np.mean(phi[union_verts])))

    replacement_5: List[Tuple[int, ...]] = []
    for k in range(5):
        rot = union_verts[k:] + union_verts[:k]
        cand_s = tuple(sorted([new_v_idx] + rot[:DIM]))
        if len(set(cand_s)) != DIM + 1 or not _valid_simplex(new_vertices[list(cand_s)], L=L):
            return None
        replacement_5.append(cand_s)

    new_simplices = [s for idx, s in enumerate(simplices) if idx not in (s1_idx, s2_idx)] + replacement_5
    return new_vertices, new_simplices, new_phi


def _propose_52(
    vertices: np.ndarray,
    simplices: List[Tuple[int, ...]],
    phi: np.ndarray,
    stars5: List[Tuple[int, List[int], List[int]]],
    rng: np.random.Generator,
    L: Optional[float],
) -> Optional[Tuple[np.ndarray, List[Tuple[int, ...]], np.ndarray]]:
    if not stars5:
        return None
    hub_v, s_list, outer = stars5[int(rng.integers(0, len(stars5)))]
    if len(outer) < DIM + 2:
        return None

    s_a = tuple(sorted(outer[: DIM + 1]))
    s_b = tuple(sorted(outer[-(DIM + 1) :]))
    if s_a == s_b:
        return None
    if not (_valid_simplex(vertices[list(s_a)], L=L) and _valid_simplex(vertices[list(s_b)], L=L)):
        return None

    s_set = set(s_list)
    remaining = [s for idx, s in enumerate(simplices) if idx not in s_set] + [s_a, s_b]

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
    return new_vertices, new_simplices, new_phi


def _propose_34(
    vertices: np.ndarray,
    simplices: List[Tuple[int, ...]],
    phi: np.ndarray,
    bipyramids: List[Tuple[Tuple[int, ...], List[int], List[int]]],
    rng: np.random.Generator,
    L: Optional[float],
) -> Optional[Tuple[np.ndarray, List[Tuple[int, ...]], np.ndarray]]:
    """
    (3,4) move: replace 3 simplices sharing a 4-vertex face `f4` with 4 simplices
    around a newly placed vertex `new_v` on the midpoint of two outer vertices.
    """
    if not bipyramids:
        return None
    f4, tri_indices, outer = bipyramids[int(rng.integers(0, len(bipyramids)))]
    if len(outer) < 2:
        return None

    chord_pair = outer[:2]
    unwrapped_c = unwrap_simplex_coords(vertices[chord_pair], L)
    new_coord = _wrap_coord(np.mean(unwrapped_c, axis=0) + rng.normal(0.0, 0.02, size=DIM), L)

    new_v = vertices.shape[0]
    new_vertices = np.vstack((vertices, new_coord[None, :]))
    new_phi = np.append(phi, float(np.mean(phi[list(f4) + chord_pair])))

    # Construct 4 6-vertex simplices from f4 + 2 vertices drawn from outer/f4
    pool = sorted(set(f4).union(outer))
    if len(pool) < 6:
        return None

    replacement_4: List[Tuple[int, ...]] = []
    for k in range(4):
        rot = pool[k:] + pool[:k]
        cand = tuple(sorted([new_v] + rot[:DIM]))
        if len(set(cand)) != DIM + 1 or not _valid_simplex(new_vertices[list(cand)], L=L):
            return None
        replacement_4.append(cand)

    tri_set = set(tri_indices)
    new_simplices = [s for idx, s in enumerate(simplices) if idx not in tri_set] + replacement_4
    return new_vertices, new_simplices, new_phi


def _propose_43(
    vertices: np.ndarray,
    simplices: List[Tuple[int, ...]],
    phi: np.ndarray,
    spines: List[Tuple[int, int, List[int]]],
    rng: np.random.Generator,
    L: Optional[float],
) -> Optional[Tuple[np.ndarray, List[Tuple[int, ...]], np.ndarray]]:
    """
    (4,3) move: replace 4 simplices sharing edge `(a, b)` with 3 non-degenerate
    6-vertex simplices spanning the outer link and edge endpoints.
    """
    if not spines:
        return None
    a, b, quad_indices = spines[int(rng.integers(0, len(spines)))]
    link = sorted({u for idx in quad_indices for u in simplices[idx] if u not in (a, b)})
    if len(link) < 4:
        return None

    # Build 3 distinct 6-vertex simplices using (a, b) plus 4-subsets of `link`
    four_subsets = list(combinations(link, 4))
    if len(four_subsets) < 3:
        return None

    replacement_3: List[Tuple[int, ...]] = []
    for sub4 in four_subsets[:3]:
        cand = tuple(sorted([a, b] + list(sub4)))
        if len(set(cand)) != DIM + 1 or not _valid_simplex(vertices[list(cand)], L=L):
            return None
        replacement_3.append(cand)

    if len({replacement_3[0], replacement_3[1], replacement_3[2]}) < 3:
        return None

    quad_set = set(quad_indices)
    new_simplices = [s for idx, s in enumerate(simplices) if idx not in quad_set] + replacement_3
    return vertices.copy(), new_simplices, phi.copy()


def _call_scalar_sweep(phi, K, M, R_local, weights, n5_now, m2, lam, xi, kappa5, gamma_vol, n5_target, step=0.15, n_steps=15, rng=None):
    if rng is None:
        rng = np.random.default_rng()
    phi_cur = np.asarray(phi, dtype=float).copy()
    for _ in range(max(1, int(n_steps))):
        scalar_sweep(phi_cur, K, M, R_local, weights, m2, lam, xi, float(step), rng)
    return phi_cur
def ergodic_5d_geometry_sweep(
    vertices: np.ndarray,
    simplices: List[Tuple[int, ...]],
    phi: np.ndarray,
    K,
    M,
    R_local: np.ndarray,
    weights: np.ndarray,
    m2: float,
    lam: float,
    xi: float,
    kappa5: float,
    gamma_vol: float,
    n5_target: int,
    n_attempts: int,
    rng: np.random.Generator,
    L: Optional[float] = None,
    move_weights: Optional[Dict[str, float]] = None,
) -> Tuple[np.ndarray, List[Tuple[int, ...]], np.ndarray, object, object, np.ndarray, np.ndarray, Dict[str, float]]:
    """
    Perform `n_attempts` ergodic 5D Pachner proposals across:
      - split_16 / collapse_61
      - split_25 / collapse_52
      - split_34 / collapse_43
    with Metropolis-Hastings reverse/forward proposal ratios.
    """
    if move_weights is None:
        move_weights = {
            "16": 0.10,
            "61": 0.10,
            "25": 0.25,
            "52": 0.25,
            "34": 0.15,
            "43": 0.15,
        }

    names = ["16", "61", "25", "52", "34", "43"]
    probs = np.array([max(0.0, float(move_weights.get(k, 0.0))) for k in names], dtype=float)
    if probs.sum() <= 0:
        probs = np.ones(len(names), dtype=float)
    probs /= probs.sum()

    tries = {k: 0 for k in names}
    accs = {k: 0 for k in names}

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

        move = names[int(rng.choice(len(names), p=probs))]
        tries[move] += 1

        n_v = vertices.shape[0]
        stars6 = _find_degree6_stars(simplices, n_v) if move == "61" else []
        stars5 = _find_degree5_stars(simplices, n_v) if move == "52" else []
        bipys = _find_34_bipyramids(simplices) if move == "34" else []
        spines = _find_43_spines(simplices, n_v) if move == "43" else []

        prop = None
        n_fwd_choices = 1
        rev_move = None

        if move == "16":
            prop = _propose_16(vertices, simplices, phi, rng, L)
            n_fwd_choices = max(1, n_s)
            rev_move = "61"
        elif move == "61":
            prop = _propose_61(vertices, simplices, phi, stars6, rng, L)
            n_fwd_choices = max(1, len(stars6))
            rev_move = "16"
        elif move == "25":
            prop = _propose_25(vertices, simplices, phi, rng, L)
            n_fwd_choices = max(1, n_s)
            rev_move = "52"
        elif move == "52":
            prop = _propose_52(vertices, simplices, phi, stars5, rng, L)
            n_fwd_choices = max(1, len(stars5))
            rev_move = "25"
        elif move == "34":
            prop = _propose_34(vertices, simplices, phi, bipys, rng, L)
            n_fwd_choices = max(1, len(bipys))
            rev_move = "43"
        elif move == "43":
            prop = _propose_43(vertices, simplices, phi, spines, rng, L)
            n_fwd_choices = max(1, len(spines))
            rev_move = "34"

        if prop is None:
            continue

        new_vertices, new_simplices, new_phi = prop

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

        # Estimate reverse candidate count on proposed complex
        new_nv = new_vertices.shape[0]
        if rev_move == "61":
            n_rev_choices = max(1, len(_find_degree6_stars(new_simplices, new_nv)))
        elif rev_move == "52":
            n_rev_choices = max(1, len(_find_degree5_stars(new_simplices, new_nv)))
        elif rev_move == "43":
            n_rev_choices = max(1, len(_find_43_spines(new_simplices, new_nv)))
        elif rev_move == "34":
            n_rev_choices = max(1, len(_find_34_bipyramids(new_simplices)))
        else:
            n_rev_choices = max(1, len(new_simplices))

        p_fwd = max(1e-12, float(probs[names.index(move)])) / float(n_fwd_choices)
        p_rev = max(1e-12, float(probs[names.index(rev_move)])) / float(n_rev_choices)
        log_hastings = math.log(p_rev / p_fwd)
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
            accs[move] += 1

    stats: Dict[str, float] = {}
    for k in names:
        stats[f"acc_{k}"] = accs[k] / max(1, tries[k])
        stats[f"try_{k}"] = float(tries[k])
    stats["acc_25_or_16"] = (accs["25"] + accs["16"]) / max(1.0, float(tries["25"] + tries["16"]))
    stats["acc_52_or_61"] = (accs["52"] + accs["61"]) / max(1.0, float(tries["52"] + tries["61"]))
    return vertices, simplices, phi, K, M, weights, R_local, stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 5D ergodic Pachner + scalar Monte Carlo test.")
    parser.add_argument("--L", type=int, default=3)
    parser.add_argument("--jitter", type=float, default=0.02)
    parser.add_argument("--m2", type=float, default=-0.5)
    parser.add_argument("--lam", type=float, default=0.25)
    parser.add_argument("--xi", type=float, default=0.25)
    parser.add_argument("--kappa5", type=float, default=0.01)
    parser.add_argument("--gamma-vol", type=float, default=0.08)
    parser.add_argument("--sweeps", type=int, default=40)
    parser.add_argument("--geom-attempts", type=int, default=32)
    parser.add_argument("--seed", type=int, default=521)
    parser.add_argument("--out", type=str, default="results/ergodic_5d_check")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    vertices, simplices, _ = build_initial_complex(args.L, jitter=args.jitter, rng=rng)
    n5_target = len(simplices)
    K, M, _ = assemble_fem_matrices(vertices, simplices, L=args.L)
    weights = np.sum(M, axis=1)
    R_local, _ = local_curvature_proxy(vertices, simplices, weights, L=args.L)
    phi = rng.normal(0.0, 0.1, size=vertices.shape[0])

    n5_hist = [len(simplices)]
    n0_hist = [vertices.shape[0]]
    agg_stats: Dict[str, float] = {}

    for _ in range(args.sweeps):
        phi, _ = metropolis_scalar_sweep(
            phi, K, M, R_local, weights, len(simplices),
            args.m2, args.lam, args.xi, args.kappa5, args.gamma_vol, n5_target,
            step_scale=0.15, n_steps=20, rng=rng
        )
        vertices, simplices, phi, K, M, weights, R_local, st = ergodic_5d_geometry_sweep(
            vertices, simplices, phi, K, M, R_local, weights,
            args.m2, args.lam, args.xi, args.kappa5, args.gamma_vol, n5_target,
            n_attempts=args.geom_attempts, rng=rng, L=args.L
        )
        n5_hist.append(len(simplices))
        n0_hist.append(vertices.shape[0])
        for k, v in st.items():
            agg_stats[k] = agg_stats.get(k, 0.0) + v / args.sweeps

    report = {
        "L": args.L,
        "seed": args.seed,
        "sweeps": args.sweeps,
        "n5_target": n5_target,
        "n5_min": int(min(n5_hist)),
        "n5_max": int(max(n5_hist)),
        "n5_mean": float(np.mean(n5_hist)),
        "n5_std": float(np.std(n5_hist)),
        "n0_min": int(min(n0_hist)),
        "n0_max": int(max(n0_hist)),
        "mean_stats": agg_stats,
    }
    out_path = os.path.join(args.out, "ergodic_5d_summary.json")
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
