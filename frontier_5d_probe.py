#!/usr/bin/env python3
"""
5D Frontier Probe:
  1. Simplicial fermionic/Dirac spectral & condensate probe on 5D complex
  2. Finite-size / scaling observables (Binder cumulant U4, susceptibility, slice profile)
  3. SU(2) edge gauge links + triangle plaquette Wilson action coupled to 5D geometry
  4. Running spectral dimension d_S(sigma) from FEM (K, M) across diffusion scales
"""

from __future__ import annotations

import argparse
import json
import math
import os
from itertools import combinations
from typing import Dict, List, Tuple

import numpy as np

from ergodic_5d_pachner import ergodic_5d_geometry_sweep
from nx5_coupled_engine import (
    assemble_fem_matrices,
    build_initial_complex,
    local_curvature_proxy,
    scalar_sweep,
)


def compute_slice_profile(vertices: np.ndarray, simplices: List[Tuple[int, ...]], n_slices: int):
    n_sl = max(2, int(n_slices))
    if not simplices or vertices.shape[0] == 0:
        counts = np.zeros(n_sl, dtype=float)
        return counts, 0.0, 0.0

    t_vals = vertices[:, -1]
    t_min, t_max = float(np.min(t_vals)), float(np.max(t_vals))
    span = max(1e-9, t_max - t_min)

    counts = np.zeros(n_sl, dtype=float)
    for s in simplices:
        t_mean = float(np.mean(t_vals[list(s)]))
        idx = int(((t_mean - t_min) / span) * n_sl)
        if idx >= n_sl:
            idx = n_sl - 1
        elif idx < 0:
            idx = 0
        counts[idx] += 1.0

    total = float(np.sum(counts))
    if total <= 0.0:
        return counts, 0.0, 0.0

    probs = counts / total
    nz = probs[probs > 0.0]
    ent = -float(np.sum(nz * np.log(nz)))
    norm_ent = ent / math.log(n_sl)
    aniso = float(np.std(probs) / max(1e-12, float(np.mean(probs))))
    return counts, norm_ent, aniso


def _quat_to_su2(q: np.ndarray) -> np.ndarray:
    """Convert 4-vector quaternion (normalized) to 2x2 special unitary matrix."""
    qn = q / max(1e-15, float(np.linalg.norm(q)))
    w, x, y, z = float(qn[0]), float(qn[1]), float(qn[2]), float(qn[3])
    return np.array(
        [
            [w + 1j * z, x + 1j * y],
            [-x + 1j * y, w - 1j * z],
        ],
        dtype=np.complex128,
    )


def _random_su2(rng: np.random.Generator, scale: float = 0.25) -> np.ndarray:
    """Near-identity SU(2) update matrix."""
    vec = rng.normal(0.0, scale, size=3)
    angle = float(np.linalg.norm(vec))
    if angle < 1e-12:
        q = np.array([1.0, 0.0, 0.0, 0.0])
    else:
        axis = vec / angle
        q = np.concatenate(([math.cos(angle)], math.sin(angle) * axis))
    return _quat_to_su2(q)


def _extract_edges_and_triangles(simplices: List[Tuple[int, ...]]):
    edges_set = set()
    tris_set = set()
    for s in simplices:
        for a, b in combinations(s, 2):
            edges_set.add((a, b) if a < b else (b, a))
        for a, b, c in combinations(s, 3):
            tri = tuple(sorted((a, b, c)))
            tris_set.add(tri)
    edges = sorted(edges_set)
    edge_idx = {e: i for i, e in enumerate(edges)}
    triangles = sorted(tris_set)
    return edges, edge_idx, triangles


def init_su2_links(simplices: List[Tuple[int, ...]], rng: np.random.Generator, spread: float = 0.3):
    edges, edge_idx, triangles = _extract_edges_and_triangles(simplices)
    links = np.zeros((len(edges), 2, 2), dtype=np.complex128)
    for i in range(len(edges)):
        links[i] = _random_su2(rng, scale=spread)
    return edges, edge_idx, triangles, links


def sync_su2_links(
    simplices: List[Tuple[int, ...]],
    old_edges: List[Tuple[int, int]],
    old_links: np.ndarray,
    rng: np.random.Generator,
    spread: float = 0.2,
):
    """Preserve gauge links on surviving edges; initialize new edges near identity."""
    old_map = {e: old_links[i] for i, e in enumerate(old_edges)}
    edges, edge_idx, triangles = _extract_edges_and_triangles(simplices)
    links = np.zeros((len(edges), 2, 2), dtype=np.complex128)
    for i, e in enumerate(edges):
        if e in old_map:
            links[i] = old_map[e]
        else:
            links[i] = _random_su2(rng, scale=spread)
    return edges, edge_idx, triangles, links


def plaquette_wilson_action(
    edges: List[Tuple[int, int]],
    edge_idx: Dict[Tuple[int, int], int],
    triangles: List[Tuple[int, int, int]],
    links: np.ndarray,
    beta_gauge: float,
) -> Tuple[float, float]:
    """
    Compute Wilson plaquette action S_W = beta * sum_tri (1 - 1/2 Re Tr U_tri)
    and mean plaquette expectation <1/2 Re Tr U_tri>.
    """
    if not triangles or beta_gauge == 0.0:
        return 0.0, 1.0

    plaq_vals = []
    for a, b, c in triangles:
        e_ab = edge_idx[(a, b)]
        e_bc = edge_idx[(b, c)]
        e_ac = edge_idx[(a, c)]
        # Oriented product U_ab * U_bc * U_ac^\dagger
        u_tri = links[e_ab] @ links[e_bc] @ links[e_ac].conj().T
        re_tr_half = 0.5 * float(np.real(np.trace(u_tri)))
        plaq_vals.append(re_tr_half)

    mean_plaq = float(np.mean(plaq_vals))
    s_wilson = float(beta_gauge) * float(np.sum(1.0 - np.array(plaq_vals)))
    return s_wilson, mean_plaq


def gauge_metropolis_sweep(
    edges: List[Tuple[int, int]],
    edge_idx: Dict[Tuple[int, int], int],
    triangles: List[Tuple[int, int, int]],
    links: np.ndarray,
    beta_gauge: float,
    n_hits: int,
    step_scale: float,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, float]:
    if len(links) == 0 or beta_gauge == 0.0:
        return links, 1.0

    # Map each edge to incident triangles for local action delta
    edge_to_tris: List[List[Tuple[int, int, int]]] = [[] for _ in range(len(edges))]
    for a, b, c in triangles:
        edge_to_tris[edge_idx[(a, b)]].append((a, b, c))
        edge_to_tris[edge_idx[(b, c)]].append((a, b, c))
        edge_to_tris[edge_idx[(a, c)]].append((a, b, c))

    def local_tri_sum(tri_list):
        tot = 0.0
        for a, b, c in tri_list:
            u_tri = links[edge_idx[(a, b)]] @ links[edge_idx[(b, c)]] @ links[edge_idx[(a, c)]].conj().T
            tot += 1.0 - 0.5 * float(np.real(np.trace(u_tri)))
        return tot

    acc = 0
    total_tries = len(links) * max(1, n_hits)
    for e_i in range(len(links)):
        inc_tris = edge_to_tris[e_i]
        if not inc_tris:
            continue
        for _ in range(n_hits):
            old_u = links[e_i].copy()
            s_old = beta_gauge * local_tri_sum(inc_tris)
            cand_u = _random_su2(rng, scale=step_scale) @ old_u
            links[e_i] = cand_u
            s_new = beta_gauge * local_tri_sum(inc_tris)
            dS = s_new - s_old
            if dS <= 0.0 or math.log(max(1e-16, rng.random())) < -dS:
                acc += 1
            else:
                links[e_i] = old_u

    _, mean_plaq = plaquette_wilson_action(edges, edge_idx, triangles, links, beta_gauge)
    return links, mean_plaq


def simplicial_fermion_probe(
    n_vertices: int,
    edges: List[Tuple[int, int]],
    links: np.ndarray,
    phi: np.ndarray,
    mass_f: float = 0.15,
) -> Dict[str, float]:
    """
    Construct a Hermitian gauge-coupled simplicial Dirac-like operator D_f of size (2*N0, 2*N0)
    using antisymmetric edge incidence parity and SU(2) link transport, plus Yukawa coupling
    to scalar phi. Evaluates spectral gap, chiral-like parity balance, and bilinear proxy.
    """
    dim_h = 2 * n_vertices
    if dim_h > 900 or len(edges) == 0:
        return {
            "fermion_gap": float("nan"),
            "chiral_imbalance": float("nan"),
            "condensate_proxy": float("nan"),
        }

    D = np.zeros((dim_h, dim_h), dtype=np.complex128)
    # Diagonal Yukawa + fermion mass term with alternating chirality sign (+1 / -1)
    for i in range(n_vertices):
        yuk = mass_f + 0.25 * float(phi[i])
        D[2 * i, 2 * i] = yuk
        D[2 * i + 1, 2 * i + 1] = -yuk

    # Off-diagonal gauge-covariant hopping along edges
    for e_i, (u, v) in enumerate(edges):
        hop = 0.5j * links[e_i]
        D[2 * u : 2 * u + 2, 2 * v : 2 * v + 2] += hop
        D[2 * v : 2 * v + 2, 2 * u : 2 * u + 2] += hop.conj().T

    evals = np.linalg.eigvalsh(D)
    pos = evals[evals > 1e-9]
    neg = evals[evals < -1e-9]
    gap = float(np.min(np.abs(evals))) if evals.size else 0.0
    # Spectral asymmetry between positive and negative eigenmodes
    chiral_imb = float((len(pos) - len(neg)) / max(1, len(pos) + len(neg)))
    # Thermal/ground-state bilinear proxy at inverse temperature beta_f = 2.0
    beta_f = 2.0
    weights_f = 1.0 / (np.exp(np.clip(beta_f * evals, -50.0, 50.0)) + 1.0)
    condensate = float(np.mean(weights_f))

    return {
        "fermion_gap": gap,
        "chiral_imbalance": chiral_imb,
        "condensate_proxy": condensate,
    }


def spectral_dimension_profile(
    K,
    weights: np.ndarray,
    sigmas: List[float] = [0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0],
) -> Dict[str, float]:
    """
    Compute heat-kernel return probability P(sigma) and effective spectral dimension
    d_S(sigma) = -2 d(ln P)/d(ln sigma) from dense FEM operator L_eff = diag(1/w) K.
    """
    n_v = weights.shape[0]
    if n_v > 900:
        return {f"dS_sigma_{s}": float("nan") for s in sigmas}

    K_dense = K.toarray() if hasattr(K, "toarray") else np.asarray(K, dtype=float)
    inv_w = 1.0 / np.maximum(weights, 1e-9)
    L_op = inv_w[:, None] * K_dense
    L_sym = 0.5 * (L_op + L_op.T)
    evals = np.clip(np.linalg.eigvalsh(L_sym), 0.0, None)

    P_vals = []
    for sig in sigmas:
        p = float(np.mean(np.exp(-sig * evals)))
        P_vals.append(max(1e-15, p))

    out: Dict[str, float] = {}
    for idx, sig in enumerate(sigmas):
        out[f"P_sigma_{sig}"] = P_vals[idx]
        if idx + 1 < len(sigmas):
            d_ln_p = math.log(P_vals[idx + 1] / P_vals[idx])
            d_ln_s = math.log(sigmas[idx + 1] / sigmas[idx])
            d_s = -2.0 * (d_ln_p / d_ln_s)
            out[f"dS_at_{sig}_to_{sigmas[idx+1]}"] = float(d_s)
    return out


def _call_scalar_sweep(phi, K, M, R_local, weights, n5_now, m2, lam, xi, kappa5, gamma_vol, n5_target, step=0.15, n_steps=15, rng=None):
    if rng is None:
        rng = np.random.default_rng()
    phi_cur = np.asarray(phi, dtype=float).copy()
    for _ in range(max(1, int(n_steps))):
        scalar_sweep(phi_cur, K, M, R_local, weights, m2, lam, xi, float(step), rng)
    return phi_cur
def binder_cumulant(x: np.ndarray) -> float:
    m2 = float(np.mean(x ** 2))
    m4 = float(np.mean(x ** 4))
    if m2 <= 1e-18:
        return float("nan")
    return 1.0 - (m4 / (3.0 * (m2 ** 2)))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 5D frontier probes (fermion, SU(2) gauge, d_S, scaling).")
    parser.add_argument("--L", type=int, default=3)
    parser.add_argument("--jitter", type=float, default=0.02)
    parser.add_argument("--m2", type=float, default=-0.5)
    parser.add_argument("--lam", type=float, default=0.20)
    parser.add_argument("--xi", type=float, default=0.25)
    parser.add_argument("--kappa5", type=float, default=0.01)
    parser.add_argument("--gamma-vol", type=float, default=0.08)
    parser.add_argument("--beta-gauge", type=float, default=1.5)
    parser.add_argument("--burnin", type=int, default=20)
    parser.add_argument("--sweeps", type=int, default=40)
    parser.add_argument("--geom-attempts", type=int, default=24)
    parser.add_argument("--seed", type=int, default=521)
    parser.add_argument("--out", type=str, default="results/frontier_5d_probe")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    vertices, simplices, _ = build_initial_complex(args.L, jitter=args.jitter, rng=rng)
    n5_target = len(simplices)
    K, M, _ = assemble_fem_matrices(vertices, simplices, L=args.L)
    weights = np.sum(M, axis=1)
    R_local, _ = local_curvature_proxy(vertices, simplices, weights, L=args.L)
    phi = rng.normal(0.0, 0.1, size=vertices.shape[0])
    edges, edge_idx, triangles, links = init_su2_links(simplices, rng=rng, spread=0.25)

    aniso_samples = []
    phi2_samples = []
    plaq_samples = []
    fermion_gaps = []
    chiral_imbs = []
    condensates = []
    dS_profiles = []
    slice_hist = []

    total_sweeps = args.burnin + args.sweeps
    for step in range(total_sweeps):
        phi = _call_scalar_sweep(
            phi, K, M, R_local, weights, len(simplices),
            args.m2, args.lam, args.xi, args.kappa5, args.gamma_vol, n5_target,
            step=0.15, n_steps=15, rng=rng
        )
        vertices, simplices, phi, K, M, weights, R_local, _ = ergodic_5d_geometry_sweep(
            vertices, simplices, phi, K, M, R_local, weights,
            args.m2, args.lam, args.xi, args.kappa5, args.gamma_vol, n5_target,
            n_attempts=args.geom_attempts, rng=rng, L=args.L
        )
        edges, edge_idx, triangles, links = sync_su2_links(
            simplices, edges, links, rng=rng, spread=0.15
        )
        links, mean_plaq = gauge_metropolis_sweep(
            edges, edge_idx, triangles, links,
            beta_gauge=args.beta_gauge, n_hits=2, step_scale=0.2, rng=rng
        )

        if step >= args.burnin:
            _, _, aniso = compute_slice_profile(vertices, simplices, max(2, args.L))
            aniso_samples.append(float(aniso))
            phi2_samples.append(float(np.mean(phi ** 2)))
            plaq_samples.append(float(mean_plaq))

            f_probe = simplicial_fermion_probe(vertices.shape[0], edges, links, phi)
            fermion_gaps.append(f_probe["fermion_gap"])
            chiral_imbs.append(f_probe["chiral_imbalance"])
            condensates.append(f_probe["condensate_proxy"])

            if len(dS_profiles) < 5:
                dS_profiles.append(spectral_dimension_profile(K, weights))

    aniso_arr = np.array(aniso_samples, dtype=float)
    phi2_arr = np.array(phi2_samples, dtype=float)

    # Average spectral dimension across collected snapshots
    dS_mean: Dict[str, float] = {}
    if dS_profiles:
        keys = dS_profiles[0].keys()
        for k in keys:
            vals = [d[k] for d in dS_profiles if not math.isnan(d[k])]
            dS_mean[k] = float(np.mean(vals)) if vals else float("nan")

    summary = {
        "L": args.L,
        "n5_target": n5_target,
        "n5_final": len(simplices),
        "n0_final": int(vertices.shape[0]),
        "n_edges_final": len(edges),
        "n_triangles_final": len(triangles),
        "beta_gauge": args.beta_gauge,
        "scaling_and_phases": {
            "mean_slice_anisotropy": float(np.mean(aniso_arr)),
            "std_slice_anisotropy": float(np.std(aniso_arr)),
            "binder_U4_anisotropy": binder_cumulant(aniso_arr - np.mean(aniso_arr)),
            "susceptibility_anisotropy": float(np.var(aniso_arr) * len(simplices)),
            "mean_phi2": float(np.mean(phi2_arr)),
            "binder_U4_phi2": binder_cumulant(phi2_arr),
        },
        "su2_gauge": {
            "mean_plaquette": float(np.mean(plaq_samples)),
            "std_plaquette": float(np.std(plaq_samples)),
        },
        "fermion_probe": {
            "mean_gap": float(np.nanmean(fermion_gaps)),
            "mean_chiral_imbalance": float(np.nanmean(chiral_imbs)),
            "mean_condensate_proxy": float(np.nanmean(condensates)),
        },
        "spectral_dimension": dS_mean,
    }

    out_file = os.path.join(args.out, "frontier_5d_summary.json")
    with open(out_file, "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
