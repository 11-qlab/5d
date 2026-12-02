#!/usr/bin/env bash
set -euo pipefail

cd ~/projects/5d

python3 - << 'PY'
clean_fn = """def _call_scalar_sweep(phi, K, M, R_local, weights, n5_now, m2, lam, xi, kappa5, gamma_vol, n5_target, step=0.15, n_steps=15, rng=None):
    if rng is None:
        rng = np.random.default_rng()
    phi_cur = np.asarray(phi, dtype=float).copy()
    for _ in range(max(1, int(n_steps))):
        scalar_sweep(phi_cur, K, M, R_local, weights, m2, lam, xi, float(step), rng)
    return phi_cur"""

for fname in ("frontier_5d_probe.py", "ergodic_5d_pachner.py"):
    with open(fname) as f:
        src = f.read()

    start_marker = "def _call_scalar_sweep("
    end_marker = "\ndef "
    s_idx = src.index(start_marker)
    e_idx = src.index(end_marker, s_idx + len(start_marker))
    src = src[:s_idx] + clean_fn + src[e_idx:]

    with open(fname, "w") as f:
        f.write(src)

print("Updated _call_scalar_sweep for in-place scalar_sweep.")
PY

python3 -m py_compile frontier_5d_probe.py ergodic_5d_pachner.py
python3 ./frontier_5d_probe.py --L 3 --burnin 5 --sweeps 8 --geom-attempts 10 --beta-gauge 1.5 --seed 521
