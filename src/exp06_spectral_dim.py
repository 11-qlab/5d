"""exp06: spectral dimension on fixed 5D torus (auto heat-kernel window).

Physics note
------------
For a d-dimensional torus with eigenvalues lambda_i of -L_5,
    d_s(sigma) = -2 d log K / d log sigma,  K(sigma) = (1/N) sum_i exp(-sigma lambda_i)
approaches d as sigma moves into the IR.  Because the smallest
eigenvalue is exactly 0 (the constant mode) the heat kernel saturates at
K -> 1/N for sigma >> 1/lambda_1, and d_s -> 0 there.  The physical
window is therefore   c1/lambda_max  <<  sigma  <<  c2/lambda_1.
We pick it automatically from the eigenvalue data.
"""
from __future__ import annotations
import argparse, json, os, sys
import numpy as np

# Make sibling imports work regardless of the caller's cwd.
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
from nx5_observables import spectral_dimension


def choose_window(eigs: np.ndarray, uv_factor=0.1, ir_factor=3.0):
    eigs = np.sort(np.asarray(eigs, dtype=float))
    nonzero = eigs[eigs > 1e-10]
    if len(nonzero) < 2:
        return 1e-3, 1e-1
    lmin = float(nonzero[0])
    lmax = float(eigs[-1])
    s_min = uv_factor / lmax
    s_max = 1.0 / (ir_factor * lmin)
    if s_max <= s_min:
        s_max = s_min * 10.0
    return s_min, s_max


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eigs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-sigma", type=int, default=60)
    ap.add_argument("--uv-factor", type=float, default=0.1)
    ap.add_argument("--ir-factor", type=float, default=3.0)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    if args.eigs.endswith(".npy"):
        eigs = np.load(args.eigs)
    else:
        eigs = np.loadtxt(args.eigs, delimiter=",")
    eigs = np.asarray(eigs, dtype=float).ravel()

    s_min, s_max = choose_window(eigs, args.uv_factor, args.ir_factor)
    sigmas = np.logspace(np.log10(s_min), np.log10(s_max), args.n_sigma)
    ds = spectral_dimension(eigs, sigmas)

    np.savetxt(os.path.join(args.out, "spectral_dimension.csv"),
               np.column_stack([sigmas, ds]),
               delimiter=",", header="sigma,d_s(sigma)", comments="")

    # honest status: torus of L<=3 simply has too few modes to reach d_s=5
    d_ir = float(ds[-5:].mean())
    d_uv = float(ds[:5].mean())
    if abs(d_ir - 5.0) < 0.5:
        status = "PASS"
    elif len(eigs) < 1000:
        status = "WARN_FINITE_VOLUME"      # cannot converge to 5 with 243 modes
    else:
        status = "WARN"

    summary = {
        "n_eigs": int(len(eigs)),
        "lambda_min": float(eigs.min()),
        "lambda_max": float(eigs.max()),
        "lambda_1_nonzero": float(np.sort(eigs[eigs > 1e-10])[0]),
        "sigma_window": [float(s_min), float(s_max)],
        "d_s_IR": d_ir,
        "d_s_UV": d_uv,
        "note": ("d_s -> 5 needs a non-empty window 1/lambda_max << sigma << "
                 "1/lambda_1.  L=3 torus (243 modes) is finite-volume limited."),
        "status": status,
    }
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    print("EXP06 COMPLETE")


if __name__ == "__main__":
    main()
