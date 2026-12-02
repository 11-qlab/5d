#!/usr/bin/env bash
set -euo pipefail

cd ~/projects/5d

python3 - << 'PY'
fixed_fn = """def _call_scalar_sweep(phi, K, M, R_local, weights, n5_now, m2, lam, xi, kappa5, gamma_vol, n5_target, step=0.15, n_steps=15, rng=None):
    if rng is None:
        rng = np.random.default_rng()
    phi_cur = phi.copy()
    for _ in range(max(1, int(n_steps))):
        res = scalar_sweep(phi_cur, K, M, R_local, weights, m2, lam, xi, float(step), rng)
        phi_cur = res[0] if isinstance(res, tuple) else res
    return phi_cur"""

for fname in ("frontier_5d_probe.py", "ergodic_5d_pachner.py"):
    with open(fname) as f:
        src = f.read()

    start_marker = "def _call_scalar_sweep("
    end_marker = "\ndef "
    s_idx = src.index(start_marker)
    e_idx = src.index(end_marker, s_idx + len(start_marker))
    src = src[:s_idx] + fixed_fn + src[e_idx:]

    with open(fname, "w") as f:
        f.write(src)

print("Fixed _call_scalar_sweep in frontier_5d_probe.py and ergodic_5d_pachner.py.")
PY

python3 -m py_compile frontier_5d_probe.py ergodic_5d_pachner.py
python3 ./frontier_5d_probe.py --L 3 --burnin 5 --sweeps 8 --geom-attempts 10 --beta-gauge 1.5 --seed 521
