#!/usr/bin/env bash
set -euo pipefail

cd ~/projects/5d

python3 - << 'PY'
import ast

with open("nx5_coupled_engine.py") as f:
    tree = ast.parse(f.read())

defs = [node.name for node in tree.body if isinstance(node, ast.FunctionDef)]
print("Functions in nx5_coupled_engine.py:", defs)
PY

python3 - << 'PY'
path = "ergodic_5d_pachner.py"
with open(path) as f:
    src = f.read()

old_import = """from nx5_coupled_engine import (
    DIM,
    assemble_fem_matrices,
    build_initial_complex,
    geometry_tests,
    local_curvature_proxy,
    metropolis_scalar_sweep,
    simplex_local_matrices_from_coords,
    total_action,
    unwrap_simplex_coords,
)"""

new_import = """from nx5_coupled_engine import (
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

    return phi_cur, acc / total_tries"""

assert old_import in src, "Could not find expected import block in ergodic_5d_pachner.py"
src = src.replace(old_import, new_import, 1)

with open(path, "w") as f:
    f.write(src)

print("Patched ergodic_5d_pachner.py with self-contained metropolis_scalar_sweep.")
PY

python3 -c "import ergodic_5d_pachner, frontier_5d_probe; print('Imports OK')"
