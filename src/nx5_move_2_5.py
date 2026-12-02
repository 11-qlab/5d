"""Minimal (2,5) move for D=5 Freudenthal-like triangulations.

Two 5-simplices sharing a 4-face (= shared 5-vertex simplex S5) plus
apexes a and b on either side form the 7-vertex set S5 ∪ {a, b}.
A (2,5) move replaces this bipyramid by 5 5-simplices, each obtained
by dropping 2 vertices of S5 and keeping both apexes... actually we
use the standard "7 vertices, 5 simplices" re-triangulation.

This implementation: given the adjacency (shared 4-face) of two
simplices, replaces them. Returns (new_simplices, dS_contribution)
or (None, 0) if the precondition is not met.
"""
import numpy as np
from itertools import combinations

def find_shared_4face(sim_a, sim_b):
    """Return the 5 shared vertices if sim_a and sim_b share a 4-simplex."""
    common = set(int(x) for x in sim_a) & set(int(x) for x in sim_b)
    if len(common) == 5:
        return tuple(sorted(common))
    return None

def move_2_5(simplices, ia, ib):
    """Attempt (2,5) move on simplices ia, ib.  Returns (new_simplex_array, ok)."""
    a, b = simplices[ia], simplices[ib]
    S5 = find_shared_4face(a, b)
    if S5 is None:
        return None, False

    apex_a = int(set(a.tolist()) - set(S5).__iter__().__class__(S5) and
                 next(iter(set(a.tolist()) - set(S5))))
    apex_b = int(next(iter(set(b.tolist()) - set(S5))))

    # Standard (2,5) re-triangulation of 7 vertices {S5 ∪ a ∪ b}:
    # 5 simplices = drop the two "diametrically opposite" pairs.
    S5_list = list(S5)
    new_simplices = []
    for i in range(5):
        for j in range(i + 1, 5):
            keep = [S5_list[k] for k in range(5) if k not in (i, j)]
            if len(keep) == 3:
                new_simplices.append(sorted(keep + [apex_a, apex_b]))

    if len(new_simplices) != 5:
        return None, False

    out = np.vstack([
        np.delete(simplices, [ia, ib], axis=0),
        np.array(new_simplices, dtype=np.int64)
    ])
    return out, True
