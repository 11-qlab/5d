#!/usr/bin/env bash
set -euo pipefail

cd ~/projects/5d

python3 - << 'PY'
# 1. Patch frontier_5d_probe.py
f_path = "frontier_5d_probe.py"
with open(f_path) as f:
    src = f.read()

old_imp = """from nx5_coupled_engine import (
    assemble_fem_matrices,
    build_initial_complex,
    compute_slice_profile,
    local_curvature_proxy,
    metropolis_scalar_sweep,
)"""

new_imp = """from nx5_coupled_engine import (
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
    return counts, norm_ent, aniso"""

assert old_imp in src, "Expected import block not found in frontier_5d_probe.py"
src = src.replace(old_imp, new_imp, 1)

# Adapt scalar_sweep call signature if needed
old_call = """        phi, _ = metropolis_scalar_sweep(
            phi, K, M, R_local, weights, len(simplices),
            args.m2, args.lam, args.xi, args.kappa5, args.gamma_vol, n5_target,
            step_scale=0.15, n_steps=15, rng=rng
        )"""
new_call = """        try:
            phi, _ = scalar_sweep(
                phi, K, M, R_local, weights, len(simplices),
                args.m2, args.lam, args.xi, args.kappa5, args.gamma_vol, n5_target,
                step_scale=0.15, n_steps=15, rng=rng
            )
        except TypeError:
            phi = scalar_sweep(phi, K, M, R_local, weights, args.m2, args.lam, args.xi, rng=rng)"""
if old_call in src:
    src = src.replace(old_call, new_call, 1)

with open(f_path, "w") as f:
    f.write(src)

# 2. Simplify ergodic_5d_pachner.py main() to use scalar_sweep with fallback
e_path = "ergodic_5d_pachner.py"
with open(e_path) as f:
    esrc = f.read()

if "from nx5_coupled_engine import (" in esrc and "scalar_sweep" not in esrc:
    esrc = esrc.replace(
        "    unwrap_simplex_coords,\n)",
        "    scalar_sweep,\n    unwrap_simplex_coords,\n)",
        1,
    )
    esrc = esrc.replace("metropolis_scalar_sweep(", "scalar_sweep(")
    with open(e_path, "w") as f:
        f.write(esrc)

print("Updated frontier_5d_probe.py and ergodic_5d_pachner.py.")
PY

python3 -c "import ergodic_5d_pachner, frontier_5d_probe; print('Imports OK')"
python3 ./frontier_5d_probe.py --L 3 --burnin 5 --sweeps 8 --geom-attempts 10 --beta-gauge 1.5 --seed 521
