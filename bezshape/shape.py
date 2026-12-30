"""
`BezierShape`: a closed (or open) surface made of tensor-product Bézier patches.

The patches are the leaves of the quadtree forest of `topology.py`. Each leaf
carries its own degree p (p-refinement) and its own (p+1, p+1, 3) control net;
continuity between leaves is not stored in the data structure but imposed by
`continuity.py` (exactly for C0, through linear constraints for G1). This keeps
h- and p-refinement local: splitting or elevating a leaf is exact and touches no
other leaf.

A reference *frame* (an ellipsoid for closed bodies, a rectangle for open terrain
patches) gives the radial parameterisation used to start a fit and the prior
surface the first fit is regularised towards.
"""

import io
import os

import numpy as np

from . import bernstein as bz
from . import topology as tp

__all__ = ["EllipsoidFrame", "PlaneFrame", "BezierShape"]


# ---------------------------------------------------------------------------
# Reference frames
# ---------------------------------------------------------------------------
class EllipsoidFrame:
    """
    Reference ellipsoid x = c + A d, |d| = 1, of a closed body.

    `params(X)` maps points to face parameters through their direction in the
    ellipsoid-normalised frame (equiangular cubed sphere); `surface(face, s, t)` is
    the ellipsoid itself, the prior shape of a first fit.
    """

    topology = "sphere"

    def __init__(self, center, A):
        self.center = np.asarray(center, dtype=float)
        self.A = np.asarray(A, dtype=float)

    @classmethod
    def fit(cls, X):
        """Best-fit ellipsoid of a point cloud: centroid, PCA axes, LSQ semi-axes."""
        X = np.asarray(X, dtype=float)
        c = X.mean(axis=0)
        _, _, Vt = np.linalg.svd(X - c, full_matrices=False)
        E = Vt.T
        if np.linalg.det(E) < 0:  # keep a right-handed frame
            E[:, 2] *= -1.0
        q = (X - c) @ E
        # (q1/a)^2 + (q2/b)^2 + (q3/c)^2 = 1 is linear in 1/a^2, 1/b^2, 1/c^2
        k, *_ = np.linalg.lstsq(q**2, np.ones(len(q)), rcond=None)
        if np.all(k > 0):
            axes = 1.0 / np.sqrt(k)
        else:  # degenerate coverage: fall back on robust extents
            axes = np.percentile(np.abs(q), 95, axis=0)
        return cls(c, E * axes)

    def params(self, X):
        d = np.linalg.solve(self.A, (np.asarray(X) - self.center).T).T
        d /= np.maximum(np.linalg.norm(d, axis=1), 1e-300)[:, None]
        return tp.direction_to_params(d)

    def surface(self, face, s, t):
        return self.center + tp.params_to_direction(face, s, t) @ self.A.T

    def to_dict(self):
        return {"frame": "ellipsoid", "center": self.center, "A": self.A}


class PlaneFrame:
    """
    Reference rectangle x = c + (2s - 1) a e1 + (2t - 1) b e2 of an open surface.

    The rectangle spans the point cloud in its principal plane; e3 = e1 x e2 is the
    outward ("up") normal of the patches.
    """

    topology = "plane"

    def __init__(self, center, E, half):
        self.center = np.asarray(center, dtype=float)
        self.E = np.asarray(E, dtype=float)  # columns e1, e2, e3
        self.half = np.asarray(half, dtype=float)  # half widths (a, b)

    @classmethod
    def fit(cls, X, up=None, pad=1.02):
        X = np.asarray(X, dtype=float)
        c = X.mean(axis=0)
        _, _, Vt = np.linalg.svd(X - c, full_matrices=False)
        E = Vt.T.copy()
        if up is None:  # default: away from the body centre (the origin), else +z
            up = c if np.linalg.norm(c) > 0 else np.array([0.0, 0.0, 1.0])
        if E[:, 2] @ up < 0:
            E[:, 2] *= -1.0
        E[:, 1] = np.cross(E[:, 2], E[:, 0])  # right-handed: e1 x e2 = e3
        q = (X - c) @ E
        lo, hi = q[:, :2].min(axis=0), q[:, :2].max(axis=0)
        c = c + E[:, :2] @ (0.5 * (lo + hi))
        return cls(c, E, pad * 0.5 * (hi - lo))

    def params(self, X):
        q = (np.asarray(X) - self.center) @ self.E
        s = np.clip(0.5 + 0.5 * q[:, 0] / self.half[0], 0.0, 1.0)
        t = np.clip(0.5 + 0.5 * q[:, 1] / self.half[1], 0.0, 1.0)
        return np.full(len(q), tp.PLANE_FACE), s, t

    def surface(self, face, s, t):
        return (self.center + ((2.0 * np.asarray(s) - 1.0) * self.half[0])[:, None] * self.E[:, 0]
                + ((2.0 * np.asarray(t) - 1.0) * self.half[1])[:, None] * self.E[:, 1])

    def to_dict(self):
        return {"frame": "plane", "center": self.center, "E": self.E, "half": self.half}


def _frame_from_dict(d):
    if str(d["frame"]) == "ellipsoid":
        return EllipsoidFrame(d["center"], d["A"])
    return PlaneFrame(d["center"], d["E"], d["half"])


# ---------------------------------------------------------------------------
# The shape
# ---------------------------------------------------------------------------
_DERIV_NAMES = {"B": "S", "Bu": "Su", "Bv": "Sv", "Buu": "Suu", "Buv": "Suv", "Bvv": "Svv"}


class BezierShape:
    """
    Piecewise Bézier surface on a cubed-sphere (or single-face) quadtree forest.

    Attributes
    ----------
    n_root : int
        Root patches per cube-face side (6 n_root^2 root patches for a closed body).
    keys : ndarray (n_leaves, 4)
        Leaf keys (face, level, i, j), sorted.
    ctrl : list of ndarray (p+1, p+1, 3)
        Control nets of the leaves.
    albedo : list of ndarray (p+1, p+1) or None
        Optional albedo field on the same patches (photometry).
    frame : EllipsoidFrame or PlaneFrame
        Reference surface (radial parameterisation, first prior).
    is_prior : bool
        True while the shape is still the untouched reference surface; the first fit
        then starts from the radial parameterisation instead of foot-point projection.
    info_density : float or None
        Data information per unit face area that scales the regularisation (set by
        the first fit, reused by later global or local fits so that the prior stays
        the same when new data arrive; see `fitting`).
    """

    def __init__(self, n_root, keys, ctrl, frame, albedo=None, is_prior=False, info_density=None):
        self.n_root = int(n_root)
        self.frame = frame
        self.topology = frame.topology
        self.is_prior = is_prior
        self.info_density = info_density
        self._cache = {}
        self._set_leaves(np.asarray(keys, dtype=np.int64), list(ctrl), albedo)

    # ------------------------------------------------------------------ setup
    def _set_leaves(self, keys, ctrl, albedo):
        """Install a new leaf set (sorted by key) and drop every topology cache."""
        order = np.lexsort(keys.T[::-1])
        self.keys = keys[order]
        self.ctrl = [np.ascontiguousarray(ctrl[k], dtype=float) for k in order]
        self.albedo = None if albedo is None else [np.asarray(albedo[k], dtype=float) for k in order]
        self.degree = np.array([c.shape[0] - 1 for c in self.ctrl])
        nb = (self.degree + 1) ** 2
        self.offset = np.concatenate([[0], np.cumsum(nb)])
        self._cache.clear()
        self._index = {tuple(k): n for n, k in enumerate(self.keys.tolist())}

    @property
    def closed(self):
        return self.topology == "sphere"

    @property
    def faces(self):
        return tuple(range(6)) if self.closed else (tp.PLANE_FACE,)

    @property
    def n_leaves(self):
        return len(self.keys)

    @property
    def n_cp(self):
        """Number of control points counted per patch (before continuity)."""
        return int(self.offset[-1])

    @property
    def leaf_h(self):
        """Leaf sizes in face-parameter units."""
        return tp.leaf_size(self.keys[:, 1], self.n_root)

    def __repr__(self):
        deg = np.unique(self.degree)
        lev = np.unique(self.keys[:, 1])
        return (f"BezierShape({self.topology}, n_root={self.n_root}, leaves={self.n_leaves}, "
                f"degrees={deg.tolist()}, levels={lev.tolist()}, control points={self.n_cp})")

    def copy(self):
        s = BezierShape(self.n_root, self.keys.copy(), [c.copy() for c in self.ctrl], self.frame,
                        None if self.albedo is None else [a.copy() for a in self.albedo],
                        self.is_prior, self.info_density)
        return s

    # ------------------------------------------------------------ constructors
    @classmethod
    def from_function(cls, func, frame, n_root=4, degree=3, level=0):
        """
        Patches interpolating a surface map func(face, s, t) -> (m, 3).

        Each leaf interpolates func at (p+1)^2 Chebyshev-Lobatto nodes. The node set is
        symmetric and contains the patch corners, so neighbouring patches share their
        edge control points: the result is C0 up to round-off.
        """
        faces = tuple(range(6)) if frame.topology == "sphere" else (tp.PLANE_FACE,)
        n = n_root << level
        f, i, j = np.meshgrid(faces, np.arange(n), np.arange(n), indexing="ij")
        keys = np.stack([f.ravel(), np.full(f.size, level), i.ravel(), j.ravel()], axis=1)
        ctrl = _interpolate(func, keys, n_root, degree)
        return cls(n_root, keys, ctrl, frame, is_prior=True)

    @classmethod
    def from_cloud(cls, points, n_root=4, degree=3, topology="sphere", up=None):
        """
        Initial shape for a point cloud: its best-fit ellipsoid (closed body) or its
        principal rectangle (open surface), as `n_root`-per-side patches of `degree`.
        """
        X = points.points if hasattr(points, "points") else np.asarray(points, dtype=float)
        if topology == "sphere":
            frame = EllipsoidFrame.fit(X)
        elif topology == "plane":
            frame = PlaneFrame.fit(X, up=up)
        else:
            raise ValueError(f"unknown topology {topology!r}")
        return cls.from_function(frame.surface, frame, n_root, degree)

    @classmethod
    def ellipsoid(cls, axes=(1.0, 1.0, 1.0), center=(0.0, 0.0, 0.0), n_root=4, degree=3):
        """Patches approximating an axis-aligned ellipsoid (a sphere by default)."""
        frame = EllipsoidFrame(center, np.diag(axes))
        return cls.from_function(frame.surface, frame, n_root, degree)

    # ------------------------------------------------------------ indexing
    def leaf_index(self, leaves):
        """
        Leaf indices from: None (all), a boolean mask, an integer index array, or a
        list of keys (face, level, i, j) / an (n, 4) key array.
        """
        if leaves is None:
            return np.arange(self.n_leaves)
        arr = np.asarray(leaves)
        if arr.dtype == bool:
            return np.flatnonzero(arr)
        if arr.ndim == 2 and arr.shape[1] == 4:
            return np.array([self._index[tuple(k)] for k in arr.tolist()], dtype=np.int64)
        return np.atleast_1d(arr).astype(np.int64)

    def leaf_keys(self, leaves):
        """Keys (as tuples) of leaves given by index."""
        return [tuple(k) for k in self.keys[self.leaf_index(leaves)].tolist()]

    def cp_leaf(self):
        """Leaf of every control point (n_cp,)."""
        return np.repeat(np.arange(self.n_leaves), np.diff(self.offset))

    # ------------------------------------------------------------ control points
    def get_cp(self):
        """All control points (n_cp, 3), leaf by leaf, local index i*(p+1)+j."""
        return np.concatenate([c.reshape(-1, 3) for c in self.ctrl])

    def set_cp(self, x):
        x = np.asarray(x, dtype=float).reshape(-1, 3)
        for k, p in enumerate(self.degree):
            self.ctrl[k] = x[self.offset[k]:self.offset[k + 1]].reshape(p + 1, p + 1, 3).copy()

    def get_albedo(self):
        return None if self.albedo is None else np.concatenate([a.ravel() for a in self.albedo])

    def set_albedo(self, a):
        a = np.asarray(a, dtype=float).ravel()
        self.albedo = [a[self.offset[k]:self.offset[k + 1]].reshape(p + 1, p + 1).copy()
                       for k, p in enumerate(self.degree)]

    def init_albedo(self, value):
        """Constant albedo field (needed before a photometric fit)."""
        self.albedo = [np.full((p + 1, p + 1), float(value)) for p in self.degree]

    # ------------------------------------------------------------ evaluation
    def _by_degree(self, leaf):
        """Groups of query rows with the same leaf degree: (p, rows, stack, row-in-stack)."""
        deg = self.degree[leaf]
        for p in np.unique(deg):
            rows = np.flatnonzero(deg == p)
            members = np.flatnonzero(self.degree == p)
            pos = np.full(self.n_leaves, -1)
            pos[members] = np.arange(len(members))
            yield int(p), rows, members, pos[leaf[rows]]

    def evaluate(self, leaf, u, v, order=0, chunk=8192):
        """
        Surface points and parameter derivatives at local parameters of given leaves.

        Returns a dict with 'S' (m, 3) and, for order >= 1, 'Su', 'Sv'; for order >= 2,
        'Suu', 'Suv', 'Svv' (derivatives with respect to the leaf's own u, v).
        """
        leaf = np.atleast_1d(np.asarray(leaf, dtype=np.int64))
        u = np.atleast_1d(np.asarray(u, dtype=float))
        v = np.atleast_1d(np.asarray(v, dtype=float))
        names = ["B"] + (["Bu", "Bv"] if order >= 1 else []) + (["Buu", "Buv", "Bvv"] if order >= 2 else [])
        out = {_DERIV_NAMES[n]: np.empty((len(leaf), 3)) for n in names}
        for p, rows, members, pos in self._by_degree(leaf):
            stack = np.stack([self.ctrl[k].reshape(-1, 3) for k in members])  # (n_p, nb, 3)
            for c0 in range(0, len(rows), chunk):
                r = rows[c0:c0 + chunk]
                basis = bz.tensor_basis(p, u[r], v[r], order)
                P = stack[pos[c0:c0 + chunk]]
                for n in names:  # batched (1, nb) @ (nb, 3) products
                    out[_DERIV_NAMES[n]][r] = (basis[n][:, None, :] @ P)[:, 0, :]
        return out

    def evaluate_albedo(self, leaf, u, v):
        """Albedo field at local parameters (m,)."""
        leaf = np.atleast_1d(np.asarray(leaf, dtype=np.int64))
        out = np.empty(len(leaf))
        for p, rows, members, pos in self._by_degree(leaf):
            stack = np.stack([self.albedo[k].ravel() for k in members])
            B = bz.tensor_basis(p, u[rows], v[rows])["B"]
            out[rows] = np.einsum("ka,ka->k", B, stack[pos])
        return out

    def normals(self, leaf, u, v):
        """Outward unit normals S_u x S_v / |S_u x S_v|."""
        ev = self.evaluate(leaf, u, v, order=1)
        N = np.cross(ev["Su"], ev["Sv"])
        return N / np.maximum(np.linalg.norm(N, axis=1), 1e-300)[:, None]

    # --------------------------------------------- face parameters <-> leaves
    def locator(self):
        if "locator" not in self._cache:
            self._cache["locator"] = tp.LeafLocator(self.keys, self.n_root)
        return self._cache["locator"]

    def locate(self, face, s, t):
        """(face, s, t) -> (leaf, u, v)."""
        return self.locator().locate(face, s, t)

    def face_params(self, leaf, u, v):
        """(leaf, u, v) -> (face, s, t)."""
        leaf = np.asarray(leaf)
        h = self.leaf_h[leaf]
        return self.keys[leaf, 0], (self.keys[leaf, 2] + u) * h, (self.keys[leaf, 3] + v) * h

    def evaluate_params(self, face, s, t, order=0):
        """Evaluate at face parameters (any leaf structure)."""
        leaf, u, v = self.locate(face, s, t)
        return self.evaluate(leaf, u, v, order)

    # ------------------------------------------------------------ adjacency
    def contacts(self):
        """Leaf pairs sharing boundary (cached until the leaf set changes)."""
        if "contacts" not in self._cache:
            self._cache["contacts"] = tp.find_contacts(self.keys, self.n_root, self.closed)
        return self._cache["contacts"]

    def neighbours(self, leaves, ring=1):
        """Leaves within `ring` steps (edge or corner contact) of the given ones."""
        if "adjacency" not in self._cache:
            adj = [set() for _ in range(self.n_leaves)]
            for c in self.contacts():
                adj[c.leaf_a].add(c.leaf_b)
                adj[c.leaf_b].add(c.leaf_a)
            # corner contacts: leaves sharing a lattice corner point
            ends, _ = tp._lattice_sides(self.keys, self.n_root)
            corners = {}
            for k in range(self.n_leaves):
                for P in ends[k, :, 0]:
                    corners.setdefault(tuple(P.tolist()), []).append(k)
            for ks in corners.values():
                for a in ks:
                    adj[a].update(ks)
            self._cache["adjacency"] = adj
        adj = self._cache["adjacency"]
        out = set(self.leaf_index(leaves).tolist())
        frontier = set(out)
        for _ in range(ring):
            frontier = set().union(*(adj[k] for k in frontier)) - out if frontier else set()
            out |= frontier
        return np.array(sorted(out), dtype=np.int64)

    def leaves_near(self, points, ring=1):
        """Leaves on which the given points project, grown by `ring` neighbour layers."""
        from .projection import project

        X = points.points if hasattr(points, "points") else np.asarray(points, dtype=float)
        proj = project(self, X)
        return self.neighbours(np.unique(proj.leaf), ring)

    # ------------------------------------------------------------ continuity
    def c0_basis(self):
        """Exact C0 basis (see continuity.c0_basis), cached."""
        if "c0" not in self._cache:
            from .continuity import c0_basis

            self._cache["c0"] = c0_basis(self)
        return self._cache["c0"]

    def g1_matrix(self):
        """G1 constraint rows (see continuity.g1_matrix), cached."""
        if "g1" not in self._cache:
            from .continuity import g1_matrix

            self._cache["g1"] = g1_matrix(self)
        return self._cache["g1"]

    def make_c0(self):
        """Snap the control points onto the C0 space (exact continuity)."""
        b = self.c0_basis()
        x = self.get_cp()
        self.set_cp(b.Z @ x[b.rep])
        if self.albedo is not None:
            a = self.get_albedo()
            self.set_albedo(b.Z @ a[b.rep])

    # ------------------------------------------------------------ refinement
    def refine(self, leaves):
        """
        h-refinement: split leaves into four children by exact de Casteljau subdivision.

        The surface does not change. Returns the keys of the new children.
        """
        idx = set(self.leaf_index(leaves).tolist())
        keys, ctrl, alb, new = [], [], [], []
        for k in range(self.n_leaves):
            f, lev, i, j = (int(x) for x in self.keys[k])
            if k not in idx:
                keys.append((f, lev, i, j))
                ctrl.append(self.ctrl[k])
                alb.append(None if self.albedo is None else self.albedo[k])
                continue
            if lev + 1 > tp.LMAX:
                raise ValueError("maximum refinement level reached")
            p = self.degree[k]
            halves = (bz.restriction_matrix(p, 0.0, 0.5), bz.restriction_matrix(p, 0.5, 1.0))
            for a in (0, 1):
                for b in (0, 1):
                    keys.append((f, lev + 1, 2 * i + a, 2 * j + b))
                    new.append(keys[-1])
                    ctrl.append(np.einsum("ai,ijc,bj->abc", halves[a], self.ctrl[k], halves[b]))
                    alb.append(None if self.albedo is None
                               else halves[a] @ self.albedo[k] @ halves[b].T)
        self._set_leaves(np.array(keys, dtype=np.int64), ctrl, None if self.albedo is None else alb)
        self._fix_degree_conflicts()
        return new

    def elevate(self, leaves, degree=None, by=1):
        """
        p-refinement: raise the degree of leaves (to `degree`, or by `by`), exactly.

        Returns the keys of the elevated leaves.
        """
        idx = self.leaf_index(leaves)
        for k in idx:
            p = int(self.degree[k])
            q = int(degree) if degree is not None else p + by
            if q < p:
                raise ValueError("degree reduction is not supported (not exact)")
            if q == p:
                continue
            E = bz.elevation_matrix(p, q)
            self.ctrl[k] = np.einsum("ai,ijc,bj->abc", E, self.ctrl[k], E)
            if self.albedo is not None:
                self.albedo[k] = E @ self.albedo[k] @ E.T
        keys = self.keys.copy()
        self._set_leaves(keys, self.ctrl, self.albedo)
        self._fix_degree_conflicts()
        return self.leaf_keys(idx)

    def _fix_degree_conflicts(self):
        """
        Along a hanging edge the finer leaf must have at least the coarser leaf's
        degree (its edge has to reproduce a piece of the coarse edge); elevate the
        finer leaves until this holds everywhere.
        """
        while True:
            need = {}
            for c in self.contacts():
                if c.size_a == c.size_b:
                    continue
                fine, coarse = (c.leaf_a, c.leaf_b) if c.size_a < c.size_b else (c.leaf_b, c.leaf_a)
                if self.degree[fine] < self.degree[coarse]:
                    need[fine] = max(need.get(fine, 0), int(self.degree[coarse]))
            if not need:
                return
            for k, q in need.items():
                E = bz.elevation_matrix(int(self.degree[k]), q)
                self.ctrl[k] = np.einsum("ai,ijc,bj->abc", E, self.ctrl[k], E)
                if self.albedo is not None:
                    self.albedo[k] = E @ self.albedo[k] @ E.T
            self._set_leaves(self.keys.copy(), self.ctrl, self.albedo)

    # ------------------------------------------------------------ meshes
    def tessellate(self, m=None, return_params=False):
        """
        Watertight triangle mesh of the surface.

        Every face is sampled on a uniform (m+1) x (m+1) grid of face parameters;
        vertices on face edges are merged through their integer lattice position, so a
        closed body gives a closed, outward-oriented mesh whatever the leaf structure.

        Parameters
        ----------
        m : int, optional
            Grid cells per face side (default: about 2 (p+1) per finest leaf, <= 256).
        return_params : bool
            Also return (face, s, t) of every vertex.

        Returns
        -------
        V : ndarray (n_v, 3), F : ndarray (n_f, 3) [, (face, s, t)]
        """
        if m is None:
            m = self.n_root * 2 ** int(self.keys[:, 1].max()) * 2 * (int(self.degree.max()) + 1)
            m = int(np.clip(m, 8, 256))
        a, b = np.meshgrid(np.arange(m + 1), np.arange(m + 1), indexing="ij")
        a, b = a.ravel(), b.ravel()
        lat, fs, ss, ts, tris = [], [], [], [], []
        for n, f in enumerate(self.faces):
            lat.append(tp.FACE_ORIGIN[f] * m + a[:, None] * tp.FACE_U[f] + b[:, None] * tp.FACE_V[f])
            fs.append(np.full(a.size, f))
            ss.append(a / m)
            ts.append(b / m)
            g = n * (m + 1) ** 2 + (a * (m + 1) + b).reshape(m + 1, m + 1)
            v00, v10, v11, v01 = g[:-1, :-1], g[1:, :-1], g[1:, 1:], g[:-1, 1:]
            tris.append(np.stack([v00, v10, v11], -1).reshape(-1, 3))
            tris.append(np.stack([v00, v11, v01], -1).reshape(-1, 3))
        lat = np.concatenate(lat)
        fs, ss, ts = np.concatenate(fs), np.concatenate(ss), np.concatenate(ts)
        _, first, inv = np.unique(lat, axis=0, return_index=True, return_inverse=True)
        F = inv.ravel()[np.concatenate(tris)]
        V = self.evaluate_params(fs[first], ss[first], ts[first])["S"]
        if return_params:
            return V, F, (fs[first], ss[first], ts[first])
        return V, F

    def boundary_curves(self, n=24):
        """Sampled patch boundaries, (n_curves, n, 3), for drawing the patch layout."""
        tau = np.linspace(0.0, 1.0, n)
        one, zero = np.ones(n), np.zeros(n)
        # (u, v) along sides 0..3 (a shared edge is drawn once from each side)
        sides = [(tau, zero), (one, tau), (tau, one), (zero, tau)]
        leaf = np.repeat(np.arange(self.n_leaves), 4 * n)
        u = np.tile(np.concatenate([s[0] for s in sides]), self.n_leaves)
        v = np.tile(np.concatenate([s[1] for s in sides]), self.n_leaves)
        S = self.evaluate(leaf, u, v)["S"]
        return S.reshape(4 * self.n_leaves, n, 3)

    # ------------------------------------------------------------ integrals
    def mass_properties(self):
        """
        Area, volume, centroid and inertia (per unit density, about the centroid).

        Exact surface integrals of the Bézier patches by Gauss quadrature, through the
        divergence theorem: V = 1/3 oint x . dA, int x_i dV = 1/2 oint x_i^2 dA_i,
        int x_i x_j dV = 1/2 oint x_i^2 x_j dA_i (i != j), int x_i^2 dV = 1/3 oint x_i^3 dA_i.
        """
        if not self.closed:
            raise ValueError("mass properties need a closed surface")
        area = vol = 0.0
        first = np.zeros(3)
        second = np.zeros((3, 3))
        for p in np.unique(self.degree):
            ng = int(np.ceil((5 * p + 2) / 2)) + 1
            x, w = np.polynomial.legendre.leggauss(ng)
            x, w = 0.5 * (x + 1.0), 0.5 * w
            U, Vv = np.meshgrid(x, x, indexing="ij")
            W = np.outer(w, w).ravel()
            leaves = np.flatnonzero(self.degree == p)
            leaf = np.repeat(leaves, W.size)
            ev = self.evaluate(leaf, np.tile(U.ravel(), len(leaves)), np.tile(Vv.ravel(), len(leaves)), 1)
            S, dA = ev["S"], np.cross(ev["Su"], ev["Sv"])
            Wt = np.tile(W, len(leaves))
            area += np.sum(Wt * np.linalg.norm(dA, axis=1))
            vol += np.sum(Wt * np.einsum("ij,ij->i", S, dA)) / 3.0
            first += 0.5 * np.sum(Wt[:, None] * S**2 * dA, axis=0)
            for i in range(3):
                for j in range(3):
                    if i == j:
                        second[i, i] += np.sum(Wt * S[:, i] ** 3 * dA[:, i]) / 3.0
                    else:
                        second[i, j] += 0.5 * np.sum(Wt * S[:, i] ** 2 * S[:, j] * dA[:, i])
        second = 0.5 * (second + second.T)
        com = first / vol
        second_c = second - vol * np.outer(com, com)  # central second moments
        inertia = np.trace(second_c) * np.eye(3) - second_c
        return {"area": area, "volume": vol, "centroid": com, "inertia": inertia}

    # ------------------------------------------------------------ I/O
    def save(self, path):
        """Save to a .npz file (keys, degrees, control points, albedo, frame)."""
        d = {
            "n_root": self.n_root,
            "keys": self.keys,
            "degree": self.degree,
            "cp": self.get_cp(),
            "is_prior": self.is_prior,
        }
        if self.info_density is not None:
            d["info_density"] = self.info_density
        if self.albedo is not None:
            d["albedo"] = self.get_albedo()
        for k, v in self.frame.to_dict().items():
            d["frame_" + k] = v
        buf = io.BytesIO()
        np.savez_compressed(buf, **d)
        _write_bytes(path, buf.getvalue())

    @classmethod
    def load(cls, path):
        z = np.load(path, allow_pickle=False)
        frame = _frame_from_dict({k[6:]: z[k] for k in z.files if k.startswith("frame_")})
        degree = z["degree"]
        offset = np.concatenate([[0], np.cumsum((degree + 1) ** 2)])
        cp = z["cp"]
        ctrl = [cp[offset[k]:offset[k + 1]].reshape(p + 1, p + 1, 3) for k, p in enumerate(degree)]
        alb = None
        if "albedo" in z.files:
            a = z["albedo"]
            alb = [a[offset[k]:offset[k + 1]].reshape(p + 1, p + 1) for k, p in enumerate(degree)]
        w = float(z["info_density"]) if "info_density" in z.files else None
        return cls(int(z["n_root"]), z["keys"], ctrl, frame, alb, bool(z["is_prior"]), w)

    def export_obj(self, path, m=None):
        """Write the tessellated surface as a Wavefront OBJ file."""
        V, F = self.tessellate(m)
        lines = [f"# BezierShape: {self!r}"]
        lines += [f"v {x:.9g} {y:.9g} {z:.9g}" for x, y, z in V]
        lines += [f"f {a + 1} {b + 1} {c + 1}" for a, b, c in F]
        _write_bytes(path, ("\n".join(lines) + "\n").encode())


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _interpolate(func, keys, n_root, degree):
    """Control nets of degree `degree` interpolating func on the given leaves."""
    p = degree
    nodes = bz.lobatto_nodes(p)
    C = bz.interpolation_matrix(p)
    h = tp.leaf_size(keys[:, 1], n_root)
    nu, nv = np.meshgrid(nodes, nodes, indexing="ij")
    s = (keys[:, 2:3] + nu.ravel()[None, :]) * h[:, None]
    t = (keys[:, 3:4] + nv.ravel()[None, :]) * h[:, None]
    f = np.repeat(keys[:, 0], nu.size)
    X = func(f, s.ravel(), t.ravel()).reshape(len(keys), p + 1, p + 1, 3)
    ctrl = np.einsum("ia,kabc,jb->kijc", C, X, C)
    return list(ctrl)


def _write_bytes(path, data, retries=5):
    """Atomic write (path.part, then rename), retried: safe on synced (OneDrive) folders."""
    import time

    path = os.fspath(path)
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    for attempt in range(retries):
        try:
            with open(path + ".part", "wb") as fh:
                fh.write(data)
            os.replace(path + ".part", path)
            return
        except OSError:
            if attempt == retries - 1:
                raise
            time.sleep(0.5 * 2**attempt)
