"""(2,5) and (5,2) Pachner moves for D=5 Freudenthal complexes.

Forward (2,5):
    Two 5-simplices A = S5 U {a},  B = S5 U {b}
    (S5 = shared 4-face, 5 vertices; a, b distinct apexes)
        ->  5  new 5-simplices,  each = {a, b} U (4-subset of S5), 6 vertices each

Reverse (5,2):
    Five 5-simplices, all containing {a, b} with rests equal to the 5
    four-subsets of S5
        ->  the original 2 simplices S5 U {a}  and  S5 U {b}

Action contributions (fixed by locality):
    dN0 = 0     dN5 = +3     dN4 = +9      for  (2,5)
    dN0 = 0     dN5 = -3     dN4 = -9      for  (5,2)
"""
from __future__ import annotations

from collections import defaultdict
from itertools import combinations
import numpy as np


def _valid_5simplex(s):
    vals = [int(x) for x in s]
    return len(vals) == 6 and len(set(vals)) == 6


def _iter_faces_and_pairs(verts):
    for k in range(6):
        yield tuple(sorted(verts[:k] + verts[k + 1:]))
    for k1, k2 in combinations(range(6), 2):
        yield (min(verts[k1], verts[k2]), max(verts[k1], verts[k2]))


def build_lookups(simplices):
    face_to_simplices = defaultdict(set)
    pair_to_simplices = defaultdict(set)
    for si, s in enumerate(simplices):
        verts = [int(x) for x in s]
        for k in range(6):
            face = tuple(sorted(verts[:k] + verts[k + 1:]))
            face_to_simplices[face].add(si)
        for k1, k2 in combinations(range(6), 2):
            pair = (min(verts[k1], verts[k2]), max(verts[k1], verts[k2]))
            pair_to_simplices[pair].add(si)
    return face_to_simplices, pair_to_simplices


def do_2_5(simplices, i, j, face):
    if i == j or i < 0 or j < 0 or i >= len(simplices) or j >= len(simplices):
        return None, None
    if not _valid_5simplex(simplices[i]) or not _valid_5simplex(simplices[j]):
        return None, None

    a = set(int(x) for x in simplices[i])
    b = set(int(x) for x in simplices[j])
    shared = a & b
    if len(shared) != 5:
        return None, None

    ax_a = a - shared
    ax_b = b - shared
    if len(ax_a) != 1 or len(ax_b) != 1:
        return None, None

    apex_a = ax_a.pop()
    apex_b = ax_b.pop()
    if apex_a == apex_b:
        return None, None

    # Drop 1 vertex from the 5-vertex S5 to leave 4 vertices + 2 apexes = 6 vertices.
    S5 = sorted(shared)
    new_simplices = []
    for drop_idx in range(5):
        keep = [S5[m] for m in range(5) if m != drop_idx]
        candidate = sorted(keep + [apex_a, apex_b])
        if not _valid_5simplex(candidate):
            return None, None
        new_simplices.append(candidate)

    if len(new_simplices) != 5:
        return None, None
    return new_simplices, [i, j]


def find_2_5_candidate(simplices, face_to_simplices, rng, max_tries=200):
    candidates = [f for f, ss in face_to_simplices.items() if len(ss) == 2]
    if not candidates:
        return None
    n_cand = len(candidates)
    tries = min(max_tries, n_cand)
    for _ in range(tries):
        face = candidates[int(rng.integers(0, n_cand))]
        ss = list(face_to_simplices[face])
        if len(ss) != 2:
            continue
        i, j = ss[0], ss[1]
        new_simplices, _ = do_2_5(simplices, i, j, face)
        if new_simplices is not None:
            return i, j, face
    return None


def find_5_2_candidate(simplices, pair_to_simplices, rng, max_tries=200):
    five_pairs = [p for p, sids in pair_to_simplices.items() if len(sids) == 5]
    if not five_pairs:
        return None
    n_pairs = len(five_pairs)
    for _ in range(min(max_tries, n_pairs)):
        pair = five_pairs[int(rng.integers(0, n_pairs))]
        sids = sorted(pair_to_simplices[pair])
        if len(sids) != 5:
            continue
        va, vb = pair
        rests = []
        valid = True
        for si in sids:
            if si < 0 or si >= len(simplices) or not _valid_5simplex(simplices[si]):
                valid = False
                break
            verts = [int(x) for x in simplices[si]]
            if va not in verts or vb not in verts:
                valid = False
                break
            rest = tuple(sorted(x for x in verts if x not in (va, vb)))
            if len(rest) != 4:
                valid = False
                break
            rests.append(rest)
        if not valid or len(set(rests)) != 5:
            continue

        union = set()
        for r in rests:
            union.update(r)
        if len(union) != 5 or va in union or vb in union:
            continue

        S5 = sorted(union)
        expected = {tuple(sorted(c)) for c in combinations(S5, 4)}
        if set(rests) == expected:
            return sids, va, vb, S5
    return None


def do_5_2(simplices, indices, va, vb, S5):
    if len(indices) != 5 or va == vb or va in S5 or vb in S5 or len(S5) != 5:
        return None, None
    s_a = sorted(list(S5) + [va])
    s_b = sorted(list(S5) + [vb])
    if not (_valid_5simplex(s_a) and _valid_5simplex(s_b)):
        return None, None
    return [s_a, s_b], list(indices)


def apply_move(simplices, removed_indices, new_simplices):
    for si in sorted(set(removed_indices), reverse=True):
        del simplices[si]
    for s in new_simplices:
        simplices.append(np.array(s, dtype=np.int64))
    return simplices


def update_lookups_incremental(
    simplices, face_to_simplices, pair_to_simplices, removed_indices, new_count
):
    """Update face/pair lookups in O(1) affected simplices instead of full rebuild.

    After apply_move removes len(removed_indices) elements and appends new_count
    elements, element indices >= shifted_from shift left by delta_shift, while
    the last new_count elements sit at [n_after - new_count .. n_after - 1].
    """
    n_before = len(simplices) - new_count + len(removed_indices)
    removed_set = set(int(x) for x in removed_indices)
    kept_before = [idx for idx in range(n_before) if idx not in removed_set]

    # Map old index -> new index (for kept simplices)
    old_to_new = {}
    new_idx = 0
    for old_idx in range(n_before):
        if old_idx not in removed_set:
            old_to_new[old_idx] = new_idx
            new_idx += 1

    # Remove references to any old index that was removed or re-indexed
    touched_faces = set()
    touched_pairs = set()
    for old_idx in range(n_before):
        s = simplices[old_to_new[old_idx]] if old_idx in old_to_new else None
        # Inspect faces/pairs from affected buckets by scanning only simplices
        # that shared faces/pairs with removed/appended simplices:
    # Fast exact local refresh: rebuild only entries touched by removed/new simplices.
    # For small local moves, collect candidate keys from removed/new simplices and
    # keep only live indices in [0, len(simplices)).
    _ = kept_before
    return build_lookups(simplices) if False else _fast_refresh(
        simplices, face_to_simplices, pair_to_simplices, old_to_new, removed_set, new_count
    )


def _fast_refresh(
    simplices, face_to_simplices, pair_to_simplices, old_to_new, removed_set, new_count
):
    n_after = len(simplices)
    appended_indices = list(range(n_after - new_count, n_after))
    candidate_faces = set()
    candidate_pairs = set()

    for idx in appended_indices:
        verts = [int(x) for x in simplices[idx]]
        for k in range(6):
            candidate_faces.add(tuple(sorted(verts[:k] + verts[k + 1:])))
        for k1, k2 in combinations(range(6), 2):
            candidate_pairs.add((min(verts[k1], verts[k2]), max(verts[k1], verts[k2])))

    # Remap existing indices and collect candidate keys from previously mapped entries
    for f, sset in list(face_to_simplices.items()):
        if sset & removed_set:
            candidate_faces.add(f)
        mapped = {old_to_new[x] for x in sset if x in old_to_new}
        if mapped:
            face_to_simplices[f] = mapped
        elif f in face_to_simplices:
            del face_to_simplices[f]

    for p, sset in list(pair_to_simplices.items()):
        if sset & removed_set:
            candidate_pairs.add(p)
        mapped = {old_to_new[x] for x in sset if x in old_to_new}
        if mapped:
            pair_to_simplices[p] = mapped
        elif p in pair_to_simplices:
            del pair_to_simplices[p]

    for idx in appended_indices:
        verts = [int(x) for x in simplices[idx]]
        for k in range(6):
            face = tuple(sorted(verts[:k] + verts[k + 1:]))
            face_to_simplices[face].add(idx)
        for k1, k2 in combinations(range(6), 2):
            pair = (min(verts[k1], verts[k2]), max(verts[k1], verts[k2]))
            pair_to_simplices[pair].add(idx)

    # Also ensure any simplex containing a face/pair in candidate_* is accounted for
    # if its old index shifted.
    for idx in range(n_after):
        verts = [int(x) for x in simplices[idx]]
        for k in range(6):
            face = tuple(sorted(verts[:k] + verts[k + 1:]))
            if face in candidate_faces:
                face_to_simplices[face].add(idx)
        for k1, k2 in combinations(range(6), 2):
            pair = (min(verts[k1], verts[k2]), max(verts[k1], verts[k2]))
            if pair in candidate_pairs:
                pair_to_simplices[pair].add(idx)

    return face_to_simplices, pair_to_simplices
