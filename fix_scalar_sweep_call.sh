#!/usr/bin/env bash
set -euo pipefail

cd ~/projects/5d

python3 - << 'PY'
import inspect
from nx5_coupled_engine import scalar_sweep
print("scalar_sweep signature:", inspect.signature(scalar_sweep))
PY

python3 - << 'PY'
helper_code = '''def _call_scalar_sweep(phi, K, M, R_local, weights, n5_now, m2, lam, xi, kappa5, gamma_vol, n5_target, step=0.15, n_steps=15, rng=None):
    import inspect
    sig = inspect.signature(scalar_sweep)
    params = sig.parameters
    # Build positional/keyword call matching nx5_coupled_engine.scalar_sweep
    kwargs = {}
    for name in ("n_steps", "steps", "rng", "seed"):
        if name in params:
            if name in ("n_steps", "steps"):
                kwargs[name] = n_steps
            elif name == "rng":
                kwargs[name] = rng
            elif name == "seed" and rng is not None:
                kwargs[name] = int(rng.integers(0, 2**31 - 1))

    # Count required positional args before defaults
    req_pos = [
        p.name for p in params.values()
        if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) and p.default is p.empty
    ]
    all_pos_candidates = [phi, K, M, R_local, weights, m2, lam, xi, step, n5_now, kappa5, gamma_vol, n5_target]
    res = scalar_sweep(*all_pos_candidates[:max(len(req_pos), 9)], **kwargs)
    if isinstance(res, tuple):
        return res[0]
    return res
'''

for fname in ("frontier_5d_probe.py", "ergodic_5d_pachner.py"):
    with open(fname) as f:
        src = f.read()

    if "def _call_scalar_sweep(" not in src:
        anchor = "def binder_cumulant(" if "def binder_cumulant(" in src else "def ergodic_5d_geometry_sweep("
        assert anchor in src, f"Anchor not found in {fname}"
        src = src.replace(anchor, helper_code + "\n\n" + anchor, 1)

    # Replace try/except or direct scalar_sweep calls inside sweep loop
    broken_block = """        try:
            phi, _ = scalar_sweep(
                phi, K, M, R_local, weights, len(simplices),
                args.m2, args.lam, args.xi, args.kappa5, args.gamma_vol, n5_target,
                step_scale=0.15, n_steps=15, rng=rng
            )
        except TypeError:
            phi = scalar_sweep(phi, K, M, R_local, weights, args.m2, args.lam, args.xi, rng=rng)"""

    clean_call = """        phi = _call_scalar_sweep(
            phi, K, M, R_local, weights, len(simplices),
            args.m2, args.lam, args.xi, args.kappa5, args.gamma_vol, n5_target,
            step=0.15, n_steps=15, rng=rng
        )"""

    if broken_block in src:
        src = src.replace(broken_block, clean_call)

    with open(fname, "w") as f:
        f.write(src)

print("Updated scalar_sweep calls in frontier_5d_probe.py and ergodic_5d_pachner.py.")
PY

python3 -m py_compile frontier_5d_probe.py ergodic_5d_pachner.py
python3 ./frontier_5d_probe.py --L 3 --burnin 5 --sweeps 8 --geom-attempts 10 --beta-gauge 1.5 --seed 521
