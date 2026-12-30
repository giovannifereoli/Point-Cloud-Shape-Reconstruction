"""
Patch layout: a forest of quadtrees on the six faces of a cube (or on one face).

Layout
------
A closed body ("sphere" topology) is parameterised on the surface of the cube
[-1, 1]^3. Each cube face carries face parameters (s, t) in [0, 1]^2 and is cut
into n_root x n_root root patches; every root patch may be split recursively into
four children (h-refinement). A leaf is identified by the integer key

    (face, level, i, j),   0 <= i, j < n_root * 2**level,

and covers [i h, (i+1) h] x [j h, (j+1) h] of its face, h = 1 / (n_root 2**level).
Its local parameters are u = s / h - i and v = t / h - j.

An open surface ("plane" topology, e.g. a local terrain model) uses face 4 only.

Exact geometry with integers
----------------------------
All adjacency questions (which leaves touch, along which part of their sides, in
which direction) are answered on an integer lattice laid over the cube surface:
face point (s, t) -> ORIGIN * R + s R U + t R V with R = n_root * 2**LMAX. Every leaf
corner is a lattice point, so shared edges, hanging (T-) junctions and the eight
cube corners (extraordinary vertices of valence 3) are found without round-off.

Face frames are chosen so that U x V is the outward normal of every face: patches
are consistently oriented and S_u x S_v points out of the body.
"""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

__all__ = [
    "LMAX",
    "FACE_ORIGIN",
    "FACE_U",
    "FACE_V",
    "cube_point",
    "cube_to_face",
    "to_equiangular",
    "from_equiangular",
    "direction_to_params",
    "params_to_direction",
    "wrap_params",
    "leaf_size",
    "Contact",
    "find_contacts",
    "LeafLocator",
    "side_indices",
]

LMAX = 24  # deepest refinement level the integer lattice can represent

# Face frames: cube point = (2 ORIGIN - 1) + 2 s U + 2 t V, outward normal = U x V
FACE_ORIGIN = np.array([[1, 0, 0], [0, 0, 0], [0, 1, 0], [0, 0, 0], [0, 0, 1], [0, 0, 0]])
FACE_U = np.array([[0, 1, 0], [0, 0, 1], [0, 0, 1], [1, 0, 0], [1, 0, 0], [0, 1, 0]])
FACE_V = np.array([[0, 0, 1], [0, 1, 0], [1, 0, 0], [0, 0, 1], [0, 1, 0], [1, 0, 0]])
# +x, -x, +y, -y, +z, -z  ->  face = 2 * axis + (sign < 0)

PLANE_FACE = 4  # the single face used by the "plane" topology


# ---------------------------------------------------------------------------
# Continuous face parameters <-> cube points <-> directions
# ---------------------------------------------------------------------------
def cube_point(face, s, t):
    """Point of the plane of `face` at face parameters (s, t), in cube coordinates."""
    face = np.asarray(face)
    O = 2.0 * FACE_ORIGIN[face] - 1.0
    return O + 2.0 * np.asarray(s)[:, None] * FACE_U[face] + 2.0 * np.asarray(t)[:, None] * FACE_V[face]


def cube_to_face(P):
    """
    Central projection of points P (m, 3) onto the cube surface.

    Returns (face, s, t) with the face given by the dominant axis of P and (s, t) the
    gnomonic face parameters, clipped to [0, 1].
    """
    P = np.asarray(P, dtype=float)
    axis = np.argmax(np.abs(P), axis=1)
    rows = np.arange(len(P))
    comp = P[rows, axis]
    face = 2 * axis + (comp < 0)
    c = P / np.abs(comp)[:, None]  # point on the cube surface
    O = 2.0 * FACE_ORIGIN[face] - 1.0
    s = 0.5 * np.einsum("ij,ij->i", c - O, FACE_U[face])
    t = 0.5 * np.einsum("ij,ij->i", c - O, FACE_V[face])
    return face, np.clip(s, 0.0, 1.0), np.clip(t, 0.0, 1.0)


def to_equiangular(s_g):
    """Gnomonic face parameter -> equiangular one (equal angles per unit of s)."""
    return 0.5 + (2.0 / np.pi) * np.arctan(2.0 * np.asarray(s_g) - 1.0)


def from_equiangular(s):
    """Inverse of `to_equiangular`."""
    return 0.5 + 0.5 * np.tan(0.5 * np.pi * (np.asarray(s) - 0.5))


def direction_to_params(d):
    """Unit directions (m, 3) -> (face, s, t) with the equiangular cubed-sphere map."""
    face, sg, tg = cube_to_face(d)
    return face, to_equiangular(sg), to_equiangular(tg)


def params_to_direction(face, s, t):
    """(face, s, t) -> unit directions (m, 3); inverse of `direction_to_params`."""
    P = cube_point(face, from_equiangular(s), from_equiangular(t))
    return P / np.linalg.norm(P, axis=1)[:, None]


def wrap_params(face, s, t, closed=True):
    """
    Bring face parameters that left [0, 1]^2 back onto the surface.

    On a closed layout a point that stepped over a face edge continues on the
    neighbouring face (through the cube geometry, continuous across the edge);
    on an open layout it is clamped to the boundary.
    """
    face = np.asarray(face).copy()
    s = np.asarray(s, dtype=float).copy()
    t = np.asarray(t, dtype=float).copy()
    out = (s < 0.0) | (s > 1.0) | (t < 0.0) | (t > 1.0)
    if not np.any(out):
        return face, s, t
    if closed:
        face[out], s[out], t[out] = cube_to_face(cube_point(face[out], s[out], t[out]))
    else:
        s[out], t[out] = np.clip(s[out], 0.0, 1.0), np.clip(t[out], 0.0, 1.0)
    return face, s, t


def leaf_size(level, n_root):
    """Side length of a leaf in face-parameter units."""
    return 1.0 / (n_root * 2.0 ** np.asarray(level, dtype=float))


# ---------------------------------------------------------------------------
# Sides of a patch
# ---------------------------------------------------------------------------
# Side numbering (natural direction of the side parameter in brackets):
#   0: v = 0 (u increasing)   1: u = 1 (v increasing)
#   2: v = 1 (u increasing)   3: u = 0 (v increasing)
_SIDE_START = np.array([[0, 0], [1, 0], [0, 1], [0, 0]])  # local (u, v) of the side start
_SIDE_END = np.array([[1, 0], [1, 1], [1, 1], [0, 1]])


def side_indices(p, side):
    """
    Flattened local indices of the boundary row and of the first inner row of a side.

    Both are ordered along the natural direction of the side. The inward cross-boundary
    derivative of the patch along the side is p * (P[row1] - P[row0]).
    """
    n = p + 1
    k = np.arange(n)
    if side == 0:
        return k * n, k * n + 1
    if side == 1:
        return p * n + k, (p - 1) * n + k
    if side == 2:
        return k * n + p, k * n + p - 1
    if side == 3:
        return k, n + k
    raise ValueError(side)


# ---------------------------------------------------------------------------
# Adjacency on the integer lattice
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Contact:
    """
    Two leaves touching along a segment of their sides.

    The segment runs on a lattice line in its canonical (increasing-coordinate)
    direction; (ta0, ta1) and (tb0, tb1) are the natural side parameters of its start
    and end on leaf A and leaf B (decreasing when that side runs the other way).
    `length` is the segment length and `size_a`, `size_b` the leaf sizes, all in
    lattice units. `valence_start` / `valence_end` are 3 when that end is a cube
    corner (an extraordinary vertex) and 0 otherwise.

    `alpha_start` / `alpha_end` are the values at the two ends of the signed G1
    weight alpha(x) of the edge (see `continuity.g1_matrix`). On a cube edge it falls
    linearly from 1 at a cube corner to 0 one root-patch length away,

        alpha(x) = max(0, 1 - x / L) - max(0, 1 - (E - x) / L),

    x the lattice coordinate along the edge, E the edge length and L the root-patch
    size (the sign makes the term point away from its corner). It is a function of
    the position only, not of the leaf layout, so refining a G1 model keeps it G1
    exactly; elsewhere alpha = 0 (parametric C1 across the edge).
    """

    leaf_a: int
    side_a: int
    ta0: float
    ta1: float
    leaf_b: int
    side_b: int
    tb0: float
    tb1: float
    length: int
    size_a: int
    size_b: int
    valence_start: int
    valence_end: int
    alpha_start: float = 0.0
    alpha_end: float = 0.0


def _lattice_sides(keys, n_root):
    """Lattice end points (n, 4, 2, 3) of the 4 sides of every leaf, natural direction."""
    R = n_root << LMAX
    f, lev, i, j = (keys[:, k].astype(np.int64) for k in range(4))
    H = np.left_shift(np.int64(1), LMAX - lev)
    a0, b0 = i * H, j * H
    O, U, V = FACE_ORIGIN[f] * R, FACE_U[f], FACE_V[f]
    out = np.empty((len(keys), 4, 2, 3), dtype=np.int64)
    for side in range(4):
        for e, uv in enumerate((_SIDE_START[side], _SIDE_END[side])):
            a = a0 + uv[0] * H
            b = b0 + uv[1] * H
            out[:, side, e] = O + a[:, None] * U + b[:, None] * V
    return out, H


def find_contacts(keys, n_root, closed=True):
    """
    All pairs of leaves that share a piece of boundary.

    Parameters
    ----------
    keys : ndarray (n, 4)
        Leaf keys (face, level, i, j).
    n_root : int
        Root patches per face side.
    closed : bool
        True for the cube ("sphere") layout: cube corners are extraordinary vertices.

    Returns
    -------
    list of Contact
    """
    R = n_root << LMAX
    ends, H = _lattice_sides(keys, n_root)
    lines = defaultdict(list)  # lattice line -> segments lying on it
    for leaf in range(len(keys)):
        for side in range(4):
            P0, P1 = ends[leaf, side]
            axis = int(np.flatnonzero(P0 != P1)[0])
            other = tuple(int(P0[k]) for k in range(3) if k != axis)
            lo, hi = sorted((int(P0[axis]), int(P1[axis])))
            rev = P0[axis] > P1[axis]
            lines[(axis, other)].append((lo, hi, leaf, side, rev))

    def natural(lo, hi, rev, x):  # side parameter of lattice coordinate x
        return (hi - x) / (hi - lo) if rev else (x - lo) / (hi - lo)

    def valence(axis, other, x):  # 3 at a cube corner, else 0 (regular or hanging)
        if not closed:
            return 0
        P = list(other)
        P.insert(axis, x)
        return 3 if all(c in (0, R) for c in P) else 0

    L = 1 << LMAX  # root-patch size in lattice units
    a0 = -2.0 * np.cos(2.0 * np.pi / 3.0)  # G1 weight at a valence-3 vertex (= 1)

    def alpha(axis, other, x):  # signed G1 weight on cube edges (Contact docstring)
        if not closed or not all(c in (0, R) for c in other):
            return 0.0
        return a0 * (max(0.0, 1.0 - x / L) - max(0.0, 1.0 - (R - x) / L))

    contacts = []
    for (axis, other), segs in lines.items():
        segs.sort()
        for a in range(len(segs)):
            lo_a, hi_a, leaf_a, side_a, rev_a = segs[a]
            for b in range(a + 1, len(segs)):
                lo_b, hi_b, leaf_b, side_b, rev_b = segs[b]
                if lo_b >= hi_a:
                    break  # sorted by start: no later segment overlaps a
                lo, hi = max(lo_a, lo_b), min(hi_a, hi_b)
                if hi <= lo or leaf_a == leaf_b:
                    continue
                contacts.append(Contact(
                    leaf_a, side_a, natural(lo_a, hi_a, rev_a, lo), natural(lo_a, hi_a, rev_a, hi),
                    leaf_b, side_b, natural(lo_b, hi_b, rev_b, lo), natural(lo_b, hi_b, rev_b, hi),
                    hi - lo, int(H[leaf_a]), int(H[leaf_b]),
                    valence(axis, other, lo), valence(axis, other, hi),
                    alpha(axis, other, lo), alpha(axis, other, hi),
                ))
    return contacts


# ---------------------------------------------------------------------------
# Point location
# ---------------------------------------------------------------------------
class LeafLocator:
    """
    Vectorised (face, s, t) -> (leaf, u, v) lookup in a quadtree forest.

    Each leaf key is encoded into one int64; for every level present in the forest the
    candidate keys of all query points are encoded the same way and searched in the
    sorted code table. Leaves tile the faces, so exactly one level matches.
    """

    def __init__(self, keys, n_root):
        self.keys = np.asarray(keys, dtype=np.int64)
        self.n_root = n_root
        self.levels = np.unique(self.keys[:, 1])
        self.lmax = int(self.levels.max())
        self.M = n_root << self.lmax  # grid size of the deepest level
        codes = self._encode(*self.keys.T)
        self.order = np.argsort(codes)
        self.codes = codes[self.order]

    def _encode(self, f, lev, i, j):
        return ((f * (self.lmax + 1) + lev) * self.M + i) * self.M + j

    def locate(self, face, s, t):
        """Leaf index and local (u, v) of face points; s, t are clipped to [0, 1]."""
        face = np.asarray(face, dtype=np.int64)
        s = np.clip(np.asarray(s, dtype=float), 0.0, 1.0)
        t = np.clip(np.asarray(t, dtype=float), 0.0, 1.0)
        leaf = np.full(len(s), -1, dtype=np.int64)
        u = np.empty(len(s))
        v = np.empty(len(s))
        todo = np.arange(len(s))
        for lev in self.levels:
            if todo.size == 0:
                break
            n = self.n_root << int(lev)
            x, y = s[todo] * n, t[todo] * n
            i = np.minimum(np.floor(x).astype(np.int64), n - 1)
            j = np.minimum(np.floor(y).astype(np.int64), n - 1)
            code = self._encode(face[todo], int(lev), i, j)
            pos = np.clip(np.searchsorted(self.codes, code), 0, len(self.codes) - 1)
            hit = self.codes[pos] == code
            idx = todo[hit]
            leaf[idx] = self.order[pos[hit]]
            u[idx] = x[hit] - i[hit]
            v[idx] = y[hit] - j[hit]
            todo = todo[~hit]
        if todo.size:
            raise RuntimeError(f"{todo.size} points fell outside every leaf (inactive face?)")
        return leaf, u, v
