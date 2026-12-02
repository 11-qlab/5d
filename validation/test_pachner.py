"""Pre-flight: verify (2,5) and (5,2) moves on L=3 Freudenthal complex."""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "src"))

import numpy as np
from nx5_geometry import freudenthal_triangulation
from nx5_pachner import (
    apply_move,
    build_lookups,
    do_2_5,
    do_5_2,
    find_2_5_candidate,
    find_5_2_candidate,
)

L = 3
_, simp0 = freudenthal_triangulation(L)
simplices = [np.array(s, dtype=np.int64) for s in simp0]
N5_before = len(simplices)

face_to_simplices, pair_to_simplices = build_lookups(simplices)
rng = np.random.default_rng(42)

# ---- Test 1: apply one valid (2,5) move ----
cand = find_2_5_candidate(simplices, face_to_simplices, rng, max_tries=500)
assert cand is not None, "no valid (2,5) candidate found"
i, j, face = cand
new_s, removed = do_2_5(simplices, i, j, face)
assert new_s is not None and len(new_s) == 5, "do_2_5 failed"
apply_move(simplices, removed, new_s)
assert len(simplices) == N5_before + 3, f"N5 = {len(simplices)} != {N5_before + 3}"
print(f"[test1] (2,5):  N5 {N5_before} -> {len(simplices)}   OK")

for si, s in enumerate(simplices):
    assert len(s) == 6 and len(set(int(x) for x in s)) == 6, f"bad simplex {si}"
print(f"[test1] all {len(simplices)} simplices valid    OK")

# ---- Test 2: apply reverse (5,2) and restore original N5 ----
face_to_simplices, pair_to_simplices = build_lookups(simplices)
cand52 = find_5_2_candidate(simplices, pair_to_simplices, rng, max_tries=500)
assert cand52 is not None, "no (5,2) candidate found after (2,5)"
indices, va, vb, S5 = cand52
new_s52, rem52 = do_5_2(simplices, indices, va, vb, S5)
assert new_s52 is not None and len(new_s52) == 2, "do_5_2 failed"
apply_move(simplices, rem52, new_s52)
assert len(simplices) == N5_before, f"N5 after reverse = {len(simplices)} != {N5_before}"
print(f"[test2] (5,2):  N5 {N5_before + 3} -> {len(simplices)}   OK")

# ---- Test 3: random walk for 40 steps, verify N5 fluctuates ----
simplices = [np.array(s, dtype=np.int64) for s in simp0]
face_to_simplices, pair_to_simplices = build_lookups(simplices)
N5_trace = [len(simplices)]
for _ in range(40):
    if rng.random() < 0.5:
        c = find_2_5_candidate(simplices, face_to_simplices, rng, max_tries=200)
        if c is not None:
            i, j, face = c
            new_s, removed = do_2_5(simplices, i, j, face)
            if new_s is not None:
                apply_move(simplices, removed, new_s)
                face_to_simplices, pair_to_simplices = build_lookups(simplices)
    else:
        c52 = find_5_2_candidate(simplices, pair_to_simplices, rng, max_tries=200)
        if c52 is not None:
            indices, va, vb, S5 = c52
            new_s52, rem52 = do_5_2(simplices, indices, va, vb, S5)
            if new_s52 is not None:
                apply_move(simplices, rem52, new_s52)
                face_to_simplices, pair_to_simplices = build_lookups(simplices)
    N5_trace.append(len(simplices))

N5_arr = np.array(N5_trace)
print(
    f"[test3] N5 range: min={N5_arr.min()}, max={N5_arr.max()}, "
    f"std={N5_arr.std(ddof=1):.2f}"
)
assert N5_arr.std(ddof=1) > 0.5, "N5 never changed — Pachner moves inactive"
print("[test3] N5 fluctuates                     OK")
print("\nALL PACHNER TESTS PASSED")
