"""5D Freudenthal triangulation, Regge curvature, minimal Pachner moves.

Physics conventions
-------------------
* In D = 5 dimensions, the Regge hinge is a 3-simplex (4 vertices),
  i.e. the codimension-2 face.  Deficit angles live on 3-simplex hinges.
* Inside a single 5-simplex, a 3-simplex hinge is contained in exactly
  two 4-faces (codimension-1).  The interior dihedral angle at the hinge
  is  pi - arccos(n0 . n1),  where n0, n1 are the OUTWARD unit normals
  to those two 4-faces.
* Total deficit at a hinge h:  delta(h) = 2*pi - sum_{s in star(h)} theta_s(h).
  On a flat 5-torus every delta(h) must be exactly zero.
"""
from __future__ import annotations
import numpy as np
from itertools import permutations, combinations

D = 5
N_PERMS = 120  # 5!  ->  N5 = 120 * L^5


# ---------------------------------------------------------------- lattice
def vertex_coords(L: int) -> np.ndarray:
    g = np.meshgrid(*[np.arange(L)] * D, indexing="ij")
    return np.stack(g, axis=-1).reshape(-1, D).astype(float)


def freudenthal_triangulation(L: int):
    """Return (coords (L**5, 5), simplices (120*L**5, 6))."""
    coords = vertex_coords(L)
    shape = (L,) * D
    simplices = []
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
        verts = tuple(int(x) for x in s)
        for f in combinations(verts, k + 1):
            out.add(f)
    return np.array(sorted(out), dtype=np.int64)


def coface_count(simplices: np.ndarray, N0: int) -> np.ndarray:
    return np.bincount(simplices.ravel(), minlength=N0)


# --------------------------------------------------------------- angles
def _outward_normal_4face(verts5: np.ndarray, face_local: list,
                          apex_local: int) -> np.ndarray:
    """Unit normal to a 4-face, oriented AWAY from the apex (outward)."""
    pts = verts5[face_local]                 # (5, 5): 5 points in R^5
    edges = pts[1:] - pts[0]                 # (4, 5): 4 independent edges
    _, _, vh = np.linalg.svd(edges)
    n = vh[-1]
    n = n / (np.linalg.norm(n) + 1e-30)
    apex = verts5[apex_local]
    if np.dot(n, apex - pts[0]) > 0:         # flip so apex is on -n side
        n = -n
    return n


def dihedral_angle_5simplex(verts5: np.ndarray, hinge_local: tuple) -> float:
    """Interior dihedral angle of one 5-simplex at a 3-simplex hinge.

    verts5      : (6, 5) coordinates of the 5-simplex
    hinge_local : 4 local indices (0..5) forming the 3-simplex hinge
    Returns theta = pi - arccos(n0 . n1)  in radians.
    """
    s = list(range(6))
    others = [i for i in s if i not in hinge_local]
    if len(hinge_local) != 4 or len(others) != 2:
        return 0.0
    f0 = list(hinge_local) + [others[0]]
    f1 = list(hinge_local) + [others[1]]
    n0 = _outward_normal_4face(verts5, f0, apex_local=others[1])
    n1 = _outward_normal_4face(verts5, f1, apex_local=others[0])
    c = float(np.clip(np.dot(n0, n1), -1.0, 1.0))
    return float(np.pi - np.arccos(c))


def deficit_angles(L: int, simplices: np.ndarray | None = None,
                   coords: np.ndarray | None = None,
                   max_hinges: int | None = None):
    """Regge deficit at each 3-simplex hinge (codim-2, 4 vertices)."""
    if simplices is None or coords is None:
        coords, simplices = freudenthal_triangulation(L)

    star: dict[tuple, list[int]] = {}
    for si, s in enumerate(simplices):
        verts = tuple(int(x) for x in s)
        for h in combinations(verts, 4):     # 4-vertex hinge = 3-simplex
            star.setdefault(h, []).append(si)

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
    """Distribute each hinge deficit equally over its 4 vertices."""
    if simplices is None or coords is None:
        coords, simplices = freudenthal_triangulation(L)
    R = np.zeros(L ** D)
    for h, d in deficit_angles(L, simplices, coords).items():
        for v in h:
            R[v] += d / 4.0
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
    containing = np.where((simplices == vertex).any(axis=1))[0]
    if len(containing) != 6:
        return None, None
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
