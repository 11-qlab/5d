"""Sanity checks for the 5D Freudenthal + Regge machinery (L=2).

Invariants verified
  * N0 = L**5, N5 = 120 * L**5                      (combinatorics)
  * every sampled Regge deficit is exactly 0        (flat torus)
  * vertex curvature distribution is finite
"""
import os, sys
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "src"))

import numpy as np
from nx5_geometry import (freudenthal_triangulation, deficit_angles,
                          regge_action, coface_count, vertex_curvature)

L = 2
D = 5
coords, simp = freudenthal_triangulation(L)
assert len(coords) == L ** D, (len(coords), L ** D)
assert len(simp) == 120 * L ** D, (len(simp), 120 * L ** D)
assert simp.shape[1] == 6, simp.shape

cc = coface_count(simp, L ** D)
print(f"L={L}  N0={L**D}  N5={len(simp)}  coface min/max = {int(cc.min())}/{int(cc.max())}")

S, counts = regge_action(L, 1.0, 0.5, 0.5, simp)
print("Regge action:", S, counts)
assert counts["N0"] == L ** D
assert counts["N5"] == 120 * L ** D

# Sample hinges and verify flat-torus deficit = 0 exactly
defs = np.array(list(deficit_angles(L, simp, coords, max_hinges=400).values()))
print(f"sampled hinges        = {len(defs)}")
print(f"max |deficit|         = {np.abs(defs).max():.3e}")
print(f"mean deficit          = {defs.mean():.3e}")
print(f"std  deficit          = {defs.std():.3e}")

R = vertex_curvature(L, simp, coords)
print(f"vertex curvature max |R| = {np.abs(R).max():.3e}")

ok = (
    len(defs) > 0
    and np.abs(defs).max() < 1e-6
    and np.abs(R).max() < 1e-6
    and counts["N5"] == 120 * L ** D
)
print("GEOMETRY CHECK PASSED" if ok else "GEOMETRY CHECK FAILED")
sys.exit(0 if ok else 1)
