#!/usr/bin/env bash
set -euo pipefail

cd ~/projects/5d

python3 - << 'PY'
import inspect
from nx5_coupled_engine import scalar_sweep
print(inspect.getsource(scalar_sweep).splitlines()[:25])
PY

python3 - << 'PY'
import inspect
from nx5_coupled_engine import scalar_sweep

lines = inspect.getsource(scalar_sweep).splitlines()
# Detect if `phi` is not the 1st parameter by checking where `len(phi)` or `phi` appears
sig_params = list(inspect.signature(scalar_sweep).parameters.keys())
print("Detected scalar_sweep params:", sig_params)

# Fallback: if `phi` is at index idx_phi, build a helper that aligns by parameter name
fixed_fn = '''def _call_scalar_sweep(phi, K, M, R_local, weights, n5_now, m2, lam, xi, kappa5, gamma_vol, n5_target, step=0.15, n_steps=15, rng=None):
    import inspect
    if rng is None:
        rng = np.random.default_rng()
    sig = inspect.signature(scalar_sweep)
    names = list(sig.parameters.keys())
    lookup = {
        "phi": None,
        "K": K, "k": K,
        "M": M, "m": M,
        "R_local": R_local, "R": R_local, "r_local": R_local, "curv": R_local,
        "weights": weights, "w": weights,
        "m2": m2,
        "lam": lam, "lambda_val": lam,
        "xi": xi,
        "step": float(step), "step_scale": float(step), "delta": float(step),
        "rng": rng,
        "n5": n5_now, "n5_now": n5_now, "n5_target": n5_target,
        "kappa5": kappa5, "gamma_vol": gamma_vol,
    }
    phi_cur = phi.copy()
    for _ in range(max(1, int(n_steps))):
        lookup["phi"] = phi_cur
        args_list = []
        for idx, pname in enumerate(names):
            if pname in lookup:
                args_list.append(lookup[pname])
            elif idx == 0:
                args_list.append(phi_cur)
            else:
                args_list.append(rng)
        res = scalar_sweep(*args_list)
        phi_cur = res[0] if isinstance(res, tuple) else res
    return phi_cur'''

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

print("Updated _call_scalar_sweep in frontier_5d_probe.py and ergodic_5d_pachner.py.")
PY

python3 -m py_compile frontier_5d_probe.py ergodic_5d_pachner.py
python3 ./frontier_5d_probe.py --L 3 --burnin 5 --sweeps 8 --geom-attempts 10 --beta-gauge 1.5 --seed 521
