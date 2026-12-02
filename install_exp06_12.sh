#!/usr/bin/env bash
set -Eeuo pipefail
cd /root/projects/5d
mkdir -p src experiments validation patches

# =====================================================================
# 1. src/nx5_geometry.py  —  Freudenthal + Regge curvature + Pachner
# =====================================================================
cat > src/nx5_geometry.py <<'EOF'
"""5D Freudenthal triangulation, Regge curvature, minimal Pachner moves."""
from __future__ import annotations
import numpy as np
from itertools import permutations, combinations

D = 5
N_PERMS = 120  # 5!

# ---------------------------------------------------------------- lattice
def vertex_coords(L: int) -> np.ndarray:
    g = np.meshgrid(*[np.arange(L)] * D, indexing="ij")
    return np.stack(g, axis=-1).reshape(-1, D).astype(float)

def freudenthal_triangulation(L: int):
    """Return (coords (L^5,5), simplices (120 L^5,6))."""
    coords = vertex_coords(L)
    simplices = []
    shape = (L,) * D
    for perm in permutations(range(D)):
        for corner in np.ndindex(*shape):
            c = np.array(corner)
            verts = [tuple(c.tolist())]
            cur = c.copy()
            for axis in perm:
                cur = cur.copy()
                cur[axis] = (cur[axis] + 1) % L
                verts.append(tuple(cur.tolist()))
            idx = [int(np.ravel_multi_index(v, shape)) for v in verts]
            simplices.append(idx)
    return coords, np.array(simplices, dtype=np.int64)

# ------------------------------------------------------------ faces & adj
def faces_of(simplices: np.ndarray, k: int) -> np.ndarray:
    """All unique k-simplices (k+1 vertices) of a 5-simplex complex."""
    out = set()
    for s in simplices:
        for f in combinations(int(x) for x in s, k + 1):
            out.add(f)
    return np.array(sorted(out), dtype=np.int64)

def coface_count(simplices: np.ndarray, N0: int) -> np.ndarray:
    return np.bincount(simplices.ravel(), minlength=N0)

# --------------------------------------------------------------- angles
def _normal_to_4simplex(pts: np.ndarray) -> np.ndarray:
    """Unit normal of a 4-simplex (5 points in R^5)."""
    edges = pts[1:] - pts[0]               # (4,5)
    _, _, vh = np.linalg.svd(edges)
    n = vh[-1]
    return n / (np.linalg.norm(n) + 1e-30)

def dihedral_angle_5simplex(verts5: np.ndarray, hinge: tuple) -> float:
    """Dihedral angle of one 5-simplex at a triangle hinge.  Flat => pi."""
    s = list(range(6))
    others = [i for i in s if i not in hinge]
    if len(others) != 3:
        return 0.0
    # Two 4-faces sharing the hinge: hinge ∪ {others[0]} and hinge ∪ {others[1]}
    n0 = _normal_to_4simplex(verts5[list(hinge) + [others[0]]])
    n1 = _normal_to_4simplex(verts5[list(hinge) + [others[1]]])
    c = float(np.clip(np.dot(n0, n1), -1.0, 1.0))
    return float(np.pi - np.arccos(c))

def deficit_angles(L: int, simplices: np.ndarray | None = None,
                   coords: np.ndarray | None = None,
                   max_hinges: int | None = None):
    """Regge deficit at each triangle hinge: 2*pi - sum_i dihedral_i."""
    if simplices is None or coords is None:
        coords, simplices = freudenthal_triangulation(L)
    # Group incident 5-simplices per hinge
    star: dict[tuple, list[int]] = {}
    for si, s in enumerate(simplices):
        for h in combinations(int(x) for x in s, 3):
            star.setdefault(tuple(sorted(h)), []).append(si)
    items = list(star.items())
    if max_hinges is not None:
        items = items[:max_hinges]
    deficits = {}
    for h, sids in items:
        ang = 0.0
        for si in sids:
            s = simplices[si]
            local = [int(np.where(s == x)[0][0]) for x in h]
            ang += dihedral_angle_5simplex(coords[s], tuple(local))
        deficits[h] = 2.0 * np.pi - ang
    return deficits

def vertex_curvature(L: int, simplices=None, coords=None) -> np.ndarray:
    """Distribute hinge deficits equally over the 3 vertices of the hinge."""
    if simplices is None or coords is None:
        coords, simplices = freudenthal_triangulation(L)
    R = np.zeros(L ** D)
    for h, d in deficit_angles(L, simplices, coords).items():
        for v in h:
            R[v] += d / 3.0
    return R

# ---------------------------------------------------------- Regge action
def regge_action(L: int, kappa0: float, kappa5: float, Delta: float,
                 simplices: np.ndarray | None = None):
    if simplices is None:
        _, simplices = freudenthal_triangulation(L)
    N0 = L ** D
    N5 = len(simplices)
    N4 = len(faces_of(simplices, 4))
    S = -kappa0 * N0 + kappa5 * N5 + Delta * N4
    return float(S), {"N0": int(N0), "N4": int(N4), "N5": int(N5)}

# ---------------------------------------------- minimal Pachner  (1,5)(5,1)
def move_1_5(simplices: np.ndarray, sim_id: int, N0: int):
    """Insert a vertex inside a 5-simplex: replace 1 -> 6 sub-simplices."""
    s = simplices[sim_id]
    new_v = N0
    subs = []
    for drop in range(6):
        sub = np.array([new_v if i == drop else int(s[i]) for i in range(6)],
                       dtype=np.int64)
        subs.append(sub)
    out = np.vstack([np.delete(simplices, sim_id, axis=0), np.array(subs)])
    return out, new_v

def move_5_1(simplices: np.ndarray, vertex: int):
    """Remove a vertex of coface-count 6 iff its star is a 5-ball (1-in / 1-out)."""
    containing = np.where((simplices == vertex).any(axis=1))[0]
    if len(containing) != 6:
        return None, None
    # Check that removing it and re-gluing gives one 5-simplex
    complement = []
    for si in containing:
        s = simplices[si]
        comp = tuple(int(x) for x in s if x != vertex)
        if len(comp) != 5:
            return None, None
        complement.append(comp)
    if len(set(complement)) != 1:
        return None, None
    new_simplex = np.array(sorted({v for c in complement for v in c}), dtype=np.int64)
    if len(new_simplex) != 6:
        return None, None
    out = np.vstack([np.delete(simplices, containing, axis=0),
                     new_simplex[None, :]])
    return out, vertex
EOF

# =====================================================================
# 2. src/nx5_observables.py  —  spectral dim, correlators, bootstrap
# =====================================================================
cat > src/nx5_observables.py <<'EOF'
"""Physics observables: spectral dimension, correlators, FSS statistics."""
from __future__ import annotations
import numpy as np

# ---------------------------------------------- spectral dimension d_s(sigma)
def spectral_dimension(eigs: np.ndarray, sigmas: np.ndarray,
                       n_random_vectors: int = 0, L=None) -> np.ndarray:
    """
    d_s(sigma) = -2 d log K(sigma) / d log sigma,
    K(sigma) = mean_i exp(-sigma * lambda_i)  (heat-kernel return prob.).
    """
    eigs = np.asarray(eigs, dtype=float)
    K = np.array([np.mean(np.exp(-s * eigs)) for s in sigmas])
    dlogK = np.gradient(np.log(K), np.log(sigmas))
    return -2.0 * dlogK

# ------------------------------------------------------------ correlator
def radial_bins(coords: np.ndarray, L: int, nbins: int = 12):
    """Approximate radial distance on the L^5 torus (minimum image)."""
    n = len(coords)
    # sample pairwise torus distances
    dx = np.abs(coords[:, None, :] - coords[None, :, :])
    dx = np.minimum(dx, L - dx)
    r = np.sqrt((dx ** 2).sum(axis=-1))
    edges = np.linspace(0, r.max() * 0.5, nbins + 1)
    centres = 0.5 * (edges[1:] + edges[:-1])
    return r, centres, edges

def curvature_correlator(coords: np.ndarray, R: np.ndarray, L: int,
                         nbins: int = 12):
    r, centres, edges = radial_bins(coords, L, nbins)
    Rc = R - R.mean()
    G = np.zeros(len(centres))
    for i, c in enumerate(centres):
        mask = (r >= edges[i]) & (r < edges[i + 1])
        if mask.any():
            G[i] = float(np.mean(Rc[:, None] * Rc[None, :] * mask))
    return centres, G

def field_correlator(coords: np.ndarray, phi_samples: np.ndarray, L: int,
                     nbins: int = 12):
    """phi_samples: (Ns, N0) or (N0,) if single config."""
    phi = np.atleast_2d(phi_samples)
    r, centres, edges = radial_bins(coords, L, nbins)
    G = np.zeros(len(centres))
    for i, c in enumerate(centres):
        mask = (r >= edges[i]) & (r < edges[i + 1])
        if mask.any():
            G[i] = float(np.mean((phi[:, :, None] * phi[:, None, :]) * mask))
    return centres, G

# ---------------------------------------------------------- statistics
def bootstrap(x: np.ndarray, n_boot: int = 2000, statistic=np.mean,
              rng: np.random.Generator | None = None):
    rng = rng or np.random.default_rng(0)
    x = np.asarray(x, dtype=float).ravel()
    n = len(x)
    boots = np.array([statistic(x[rng.integers(0, n, n)]) for _ in range(n_boot)])
    return float(statistic(x)), float(boots.std(ddof=1))

def jackknife(x: np.ndarray, statistic=np.mean):
    x = np.asarray(x, dtype=float).ravel()
    n = len(x)
    full = float(statistic(x))
    jk = np.array([statistic(np.delete(x, i)) for i in range(n)])
    bias = (n - 1) * (jk.mean() - full)
    err = np.sqrt((n - 1) * np.mean((jk - jk.mean()) ** 2))
    return full, float(err), float(bias)

def binder_cumulant(m: np.ndarray) -> float:
    m = np.asarray(m, dtype=float).ravel()
    m2 = np.mean(m ** 2)
    m4 = np.mean(m ** 4)
    return float(1.0 - m4 / (3.0 * m2 ** 2 + 1e-30))

def susceptibility(m: np.ndarray, V: int) -> float:
    m = np.asarray(m, dtype=float).ravel()
    return float(V * (np.mean(m ** 2) - np.mean(m) ** 2))

def fit_exponential(r: np.ndarray, G: np.ndarray):
    """fit G(r) = A exp(-r/xi); returns (A, xi, residuals)."""
    r = np.asarray(r, float); G = np.asarray(G, float)
    pos = G > 0
    if pos.sum() < 3:
        return float("nan"), float("nan"), float("nan")
    logG = np.log(G[pos])
    A = np.polyfit(r[pos], logG, 1)
    xi = -1.0 / A[0] if A[0] != 0 else float("nan")
    pred = np.polyval(A, r[pos])
    resid = np.sqrt(np.mean((logG - pred) ** 2))
    return float(np.exp(A[1])), float(xi), float(resid)
EOF

# =====================================================================
# 3. src/nx5_cdt.py  —  Metropolis geometry+matter sweep  (exp08 scaffold)
# =====================================================================
cat > src/nx5_cdt.py <<'EOF'
"""5D CDT: Metropolis over Freudenthal + (1,5)/(5,1) Pachner moves."""
from __future__ import annotations
import argparse, json, os, time
import numpy as np
from nx5_geometry import (freudenthal_triangulation, regge_action,
                          move_1_5, move_5_1)
from nx5_observables import binder_cumulant

def matter_phi2(phi: np.ndarray) -> float:
    return float(np.mean(phi ** 2))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", type=int, default=3)
    ap.add_argument("--kappa0", type=float, default=1.0)
    ap.add_argument("--kappa5", type=float, default=0.5)
    ap.add_argument("--Delta", type=float, default=0.5)
    ap.add_argument("--m2", type=float, default=0.5)
    ap.add_argument("--lam", type=float, default=0.1)
    ap.add_argument("--burnin", type=int, default=200)
    ap.add_argument("--sweeps", type=int, default=1000)
    ap.add_argument("--measure-every", type=int, default=10)
    ap.add_argument("--seed", type=int, default=525)
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--skip-curvature", action="store_true")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    os.makedirs(args.out, exist_ok=True)

    print(f"[1/5] Building periodic 5D simplicial geometry L={args.L}...")
    coords, simplices = freudenthal_triangulation(args.L)
    N0 = len(coords)

    print("[2/5] Initial Regge action...")
    S_geom, counts = regge_action(args.L, args.kappa0, args.kappa5, args.Delta, simplices)
    print(f"       S_geom={S_geom:.6f}  {counts}")

    print("[3/5] Sampling geometry (Metropolis on volume)...")
    phi = rng.normal(0.0, 0.1, size=N0)
    acc = 0
    S = S_geom
    m_samples, acc_samples, S_samples, N5_samples = [], [], [], []

    for sweep in range(args.burnin + args.sweeps):
        do_measure = (sweep >= args.burnin) and ((sweep - args.burnin) % args.measure_every == 0)
        # 1) try a geometric move
        if rng.random() < 0.5:
            sid = int(rng.integers(0, len(simplices)))
            new_simplices, new_v = move_1_5(simplices, sid, N0)
            phi_new = np.concatenate([phi, [0.0]])
            N0_new = N0 + 1
        else:
            v = int(rng.integers(0, N0))
            new_simplices, removed = move_5_1(simplices, v)
            if new_simplices is None:
                new_simplices = simplices
                phi_new = phi
                N0_new = N0
            else:
                phi_new = np.delete(phi, v)
                N0_new = N0 - 1
        S_new, _ = regge_action(args.L, args.kappa0, args.kappa5, args.Delta, new_simplices)
        dS = S_new - S
        if dS <= 0 or rng.random() < np.exp(-dS):
            simplices, S, N0, phi = new_simplices, S_new, N0_new, phi_new
            acc += 1
        # 2) matter heat-bath on a few sites
        for _ in range(20):
            i = int(rng.integers(0, N0))
            old = phi[i]
            new = old + rng.normal(0, 0.3)
            dS_m = 0.5 * args.m2 * (new ** 2 - old ** 2) + 0.25 * args.lam * (new ** 4 - old ** 4)
            if dS_m <= 0 or rng.random() < np.exp(-dS_m):
                phi[i] = new

        if do_measure:
            m_samples.append(float(np.mean(phi)))
            acc_samples.append(acc / (sweep + 1))
            S_samples.append(S)
            N5_samples.append(len(simplices))
            if (len(m_samples) % 10) == 0:
                print(f"       sample {len(m_samples)} S={S:.3f} <phi2>={matter_phi2(phi):.5f} N5={len(simplices)}")

    print("[4/5] Computing observables...")
    m = np.array(m_samples)
    summary = {
        "L": args.L,
        "kappa0": args.kappa0, "kappa5": args.kappa5, "Delta": args.Delta,
        "m2": args.m2, "lam": args.lam,
        "burnin": args.burnin, "production_sweeps": args.sweeps,
        "samples": len(m_samples),
        "mean_action": float(np.mean(S_samples)),
        "mean_N5": float(np.mean(N5_samples)),
        "std_N5": float(np.std(N5_samples)),
        "mean_magnetization": float(np.mean(m)),
        "binder_cumulant": binder_cumulant(m),
        "mean_acceptance": float(np.mean(acc_samples)),
        "seed": args.seed,
    }

    print("[5/5] Saving...")
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    print("CDT EXPERIMENT COMPLETE")

if __name__ == "__main__":
    main()
EOF

# =====================================================================
# 4. src/exp06_spectral_dim.py  —  reads eigs, prints d_s(sigma)
# =====================================================================
cat > src/exp06_spectral_dim.py <<'EOF'
"""exp06: spectral dimension flow on fixed 5D torus."""
from __future__ import annotations
import argparse, json, os
import numpy as np
from nx5_observables import spectral_dimension

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eigs", required=True, help="path to eigenvalues .npy/.csv")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sigma-min", type=float, default=1e-3)
    ap.add_argument("--sigma-max", type=float, default=1e1)
    ap.add_argument("--n-sigma", type=int, default=40)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    if args.eigs.endswith(".npy"):
        eigs = np.load(args.eigs)
    else:
        eigs = np.loadtxt(args.eigs, delimiter=",")
    sigmas = np.logspace(np.log10(args.sigma_min), np.log10(args.sigma_max), args.n_sigma)
    ds = spectral_dimension(eigs, sigmas)

    np.savetxt(os.path.join(args.out, "spectral_dimension.csv"),
               np.column_stack([sigmas, ds]), delimiter=",",
               header="sigma,d_s(sigma)", comments="")
    summary = {
        "n_eigs": int(len(eigs)),
        "lambda_min": float(eigs.min()),
        "lambda_max": float(eigs.max()),
        "d_s_IR": float(ds[-5:].mean()),
        "d_s_UV": float(ds[:5].mean()),
        "status": "PASS" if abs(ds[-5:].mean() - 5.0) < 0.1 else "WARN",
    }
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    print("EXP06 COMPLETE")

if __name__ == "__main__":
    main()
EOF

# =====================================================================
# 5. src/exp11_fss.py  —  finite-size scaling aggregator
# =====================================================================
cat > src/exp11_fss.py <<'EOF'
"""exp11: aggregate Binder / chi across L and m2; report crossings."""
from __future__ import annotations
import argparse, glob, json, os
import numpy as np
from nx5_observables import bootstrap

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    rows = []
    for p in glob.glob(os.path.join(args.root, "**", "summary.json"), recursive=True):
        with open(p) as f:
            d = json.load(f)
        rows.append(d)

    if not rows:
        print("no summaries found"); return
    Ls = sorted({r["L"] for r in rows})
    m2s = sorted({round(r["m2"], 4) for r in rows})

    B = np.full((len(Ls), len(m2s)), np.nan)
    M = np.full((len(Ls), len(m2s)), np.nan)
    X = np.full((len(Ls), len(m2s)), np.nan)
    for r in rows:
        i = Ls.index(r["L"]); j = m2s.index(round(r["m2"], 4))
        B[i, j] = r.get("binder_cumulant", np.nan)
        M[i, j] = r.get("mean_magnetization", np.nan)
        X[i, j] = (r.get("L") ** 5) * max(0.0, r.get("mean_phi2", 0.0) - r.get("mean_magnetization", 0.0) ** 2)

    np.savetxt(os.path.join(args.out, "binder.csv"), B, delimiter=",",
               header=",".join(str(L) for L in Ls), comments="")
    np.savetxt(os.path.join(args.out, "chi.csv"), X, delimiter=",",
               header=",".join(str(L) for L in Ls), comments="")

    crossings = {}
    for a in range(len(Ls)):
        for b in range(a + 1, len(Ls)):
            ba, bb = B[a], B[b]
            diff = ba - bb
            for j in range(len(m2s) - 1):
                if np.isfinite(diff[j]) and np.isfinite(diff[j + 1]) and diff[j] * diff[j + 1] < 0:
                    crossings[f"L{Ls[a]}_vs_L{Ls[b]}"] = float(m2s[j])
    summary = {"Ls": Ls, "m2_grid": m2s, "binder_crossings": crossings}
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    print("EXP11 COMPLETE")

if __name__ == "__main__":
    main()
EOF

# =====================================================================
# 6. experiments/run_exp06_spectral_dim.sh
# =====================================================================
cat > experiments/run_exp06_spectral_dim.sh <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
cd /root/projects/5d

# Produce eigenvalues from the existing FEM solver
python3 -u src/nx5_scalar_fem.py \
  --L 3 --m2 0.5 --lam 0.1 \
  --burnin 1 --sweeps 1 --measure-every 1 \
  --seed 521 --out results/exp06_spectral

# Spectral dimension from the eigenvalues
python3 -u src/exp06_spectral_dim.py \
  --eigs results/exp06_spectral/eigenvalues.csv \
  --out  results/exp06_spectral
EOF
chmod +x experiments/run_exp06_spectral_dim.sh

# =====================================================================
# 7. experiments/run_exp08_cdt_scan.sh
# =====================================================================
cat > experiments/run_exp08_cdt_scan.sh <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
cd /root/projects/5d
mkdir -p results/exp08_cdt

for k0 in 0.5 1.0 1.5 2.0 2.5; do
  for k5 in 0.0 0.5 1.0 1.5; do
    tag="k0_${k0}_k5_${k5}"
    echo "== exp08 $tag =="
    python3 -u src/nx5_cdt.py \
      --L 3 --kappa0 "$k0" --kappa5 "$k5" --Delta 0.5 \
      --m2 0.5 --lam 0.1 \
      --burnin 200 --sweeps 1000 --measure-every 10 \
      --seed $((525 + RANDOM % 100)) \
      --out "results/exp08_cdt/$tag" \
      --skip-curvature
  done
done
EOF
chmod +x experiments/run_exp08_cdt_scan.sh

# =====================================================================
# 8. experiments/run_exp11_fss.sh
# =====================================================================
cat > experiments/run_exp11_fss.sh <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
cd /root/projects/5d
mkdir -p results/exp11_fss

for L in 2 3 4; do
  for m2 in 0.0 0.1 0.2 0.3 0.4 0.5 0.6; do
    for seed in 521 522 523 524; do
      tag="L${L}_m2_${m2}_s${seed}"
      echo "== exp11 $tag =="
      python3 -u src/nx5_scalar_fem.py \
        --L "$L" --m2 "$m2" --lam 0.1 \
        --burnin 300 --sweeps 2000 --measure-every 5 \
        --seed "$seed" \
        --out "results/exp11_fss/$tag"
    done
  done
done

python3 -u src/exp11_fss.py \
  --root results/exp11_fss \
  --out  results/exp11_fss
EOF
chmod +x experiments/run_exp11_fss.sh

# =====================================================================
# 9. Patch run_all.sh — append exp06 / exp08 / exp11
# =====================================================================
cat > patches/run_all_exp06_12.patch <<'EOF'
--- a/run_all.sh
+++ b/run_all.sh
@@
 run_experiment \
     exp05_validation \
     bash validation/audit.sh
 
+run_experiment \
+    exp06_spectral_dim \
+    bash experiments/run_exp06_spectral_dim.sh
+
+run_experiment \
+    exp08_cdt_scan \
+    bash experiments/run_exp08_cdt_scan.sh
+
+run_experiment \
+    exp11_fss \
+    bash experiments/run_exp11_fss.sh
+
 echo
 echo "=========================================="
 echo "ALL EXPERIMENTS COMPLETED"
EOF

# Apply the patch if it hasn't been applied yet
if grep -q "exp06_spectral_dim" run_all.sh 2>/dev/null; then
    echo "[patch] run_all.sh already contains exp06 entry, skipping."
else
    patch -p1 < patches/run_all_exp06_12.patch || {
        echo "[patch] context mismatch — appending at end instead."
        cat >> run_all.sh <<'APPEND_EOF'

# --- exp06/08/11 appended by install_exp06_12.sh ---
run_experiment exp06_spectral_dim bash experiments/run_exp06_spectral_dim.sh
run_experiment exp08_cdt_scan     bash experiments/run_exp08_cdt_scan.sh
run_experiment exp11_fss          bash experiments/run_exp11_fss.sh
APPEND_EOF
    }
fi

# =====================================================================
# 10. Patch commands.txt — append new experiment commands
# =====================================================================
cat > patches/commands_exp06_12.patch <<'EOF'
--- a/commands.txt
+++ b/commands.txt
@@
 ./run_all.sh 2>&1 | tee "logs/${name}.log"
 
 echo "Exit status: ${PIPESTATUS[0]}"
+
+# ============================================================
+# exp06: spectral dimension
+# ============================================================
+name="exp06_spectral_dim"
+bash experiments/run_exp06_spectral_dim.sh 2>&1 | tee "logs/${name}.log"
+echo "Exit status: ${PIPESTATUS[0]}"
+
+# ============================================================
+# exp08: 5D CDT scan over (kappa0, kappa5)
+# ============================================================
+name="exp08_cdt_scan"
+bash experiments/run_exp08_cdt_scan.sh 2>&1 | tee "logs/${name}.log"
+echo "Exit status: ${PIPESTATUS[0]}"
+
+# ============================================================
+# exp11: finite-size scaling of phi^4
+# ============================================================
+name="exp11_fss"
+bash experiments/run_exp11_fss.sh 2>&1 | tee "logs/${name}.log"
+echo "Exit status: ${PIPESTATUS[0]}"
EOF

if grep -q "exp06_spectral_dim" commands.txt 2>/dev/null; then
    echo "[patch] commands.txt already contains exp06 entry, skipping."
else
    patch -p1 < patches/commands_exp06_12.patch || {
        echo "[patch] context mismatch — appending at end instead."
        cat >> commands.txt <<'APPEND_EOF'

# ============================================================
# exp06 / exp08 / exp11 appended by install_exp06_12.sh
# ============================================================
name="exp06_spectral_dim";  bash experiments/run_exp06_spectral_dim.sh 2>&1 | tee "logs/${name}.log"; echo "Exit status: ${PIPESTATUS[0]}"
name="exp08_cdt_scan";      bash experiments/run_exp08_cdt_scan.sh     2>&1 | tee "logs/${name}.log"; echo "Exit status: ${PIPESTATUS[0]}"
name="exp11_fss";           bash experiments/run_exp11_fss.sh          2>&1 | tee "logs/${name}.log"; echo "Exit status: ${PIPESTATUS[0]}"
APPEND_EOF
    }
fi

# =====================================================================
# 11. Self-test: geometry module on L=2 must give zero total deficit
# =====================================================================
cat > validation/check_geometry_exp06.py <<'EOF'
"""Sanity: sum of Regge deficits on a flat 5-torus must vanish."""
import numpy as np
from nx5_geometry import (freudenthal_triangulation, deficit_angles,
                          regge_action, coface_count)
L = 2
coords, simp = freudenthal_triangulation(L)
assert len(simp) == 120 * L**5, (len(simp), 120 * L**5)
assert simp.shape[1] == 6
cc = coface_count(simp, L**5)
print(f"L={L}  N0={L**5}  N5={len(simp)}  coface min/max = {cc.min()}/{cc.max()}")
S, counts = regge_action(L, 1.0, 0.5, 0.5, simp)
print("Regge action:", S, counts)
# Full deficit angle survey on L=2 (small enough)
deficits = np.array(list(deficit_angles(L, simp, coords).values()))
print(f"number of hinges      = {len(deficits)}")
print(f"sum of deficits       = {deficits.sum():.6e}")
print(f"max |deficit|         = {np.abs(deficits).max():.6e}")
print("GEOMETRY CHECK PASSED" if abs(deficits.sum()) < 1e-6 else "GEOMETRY CHECK WARN")
EOF

echo
echo "==========================================================="
echo "  INSTALL COMPLETE — new files:"
echo "  src/nx5_geometry.py"
echo "  src/nx5_observables.py"
echo "  src/nx5_cdt.py"
echo "  src/exp06_spectral_dim.py"
echo "  src/exp11_fss.py"
echo "  experiments/run_exp06_spectral_dim.sh"
echo "  experiments/run_exp08_cdt_scan.sh"
echo "  experiments/run_exp11_fss.sh"
echo "  validation/check_geometry_exp06.py"
echo "  patches/run_all_exp06_12.patch"
echo "  patches/commands_exp06_12.patch"
echo
echo "  Next steps:"
echo "    1) cd /root/projects/5d && python3 validation/check_geometry_exp06.py"
echo "    2) bash experiments/run_exp06_spectral_dim.sh"
echo "    3) bash experiments/run_exp08_cdt_scan.sh"
echo "    4) bash experiments/run_exp11_fss.sh"
echo "==========================================================="
