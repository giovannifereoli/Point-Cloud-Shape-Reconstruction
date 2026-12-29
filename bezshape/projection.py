"""
Foot points: the surface point closest to each measured point.

For a point x with covariance Sigma the foot point minimises the Mahalanobis
distance (x - S(u, v))^T Sigma^-1 (x - S(u, v)) over the whole surface. The
iteration runs in face parameters (face, s, t), not inside one patch: after each
Newton step the point is re-located in the quadtree, so it moves freely across
patch boundaries, and across cube edges through `topology.wrap_params`.

Start values come from the nearest sample of a dense surface tessellation (a k-d
tree), or from the radial parameterisation of the reference frame.
"""

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from . import topology as tp

__all__ = ["Projection", "project", "radial_params"]


@dataclass
class Projection:
    """
    Foot points of a set of points.

    Attributes
    ----------
    face, s, t : ndarray (m,)
        Face parameters of the foot points.
    leaf, u, v : ndarray (m,)
        Leaf and local parameters.
    S, Su, Sv : ndarray (m, 3)
        Foot points and parameter derivatives there.
    normal : ndarray (m, 3)
        Outward unit normals.
    residual : ndarray (m, 3)
        x - S.
    inside : ndarray (m,) bool
        False where an open surface clamped the foot point to its border (the point
        lies beyond the modelled area and should not be fitted).
    """

    face: np.ndarray
    s: np.ndarray
    t: np.ndarray
    leaf: np.ndarray
    u: np.ndarray
    v: np.ndarray
    S: np.ndarray
    Su: np.ndarray
    Sv: np.ndarray
    normal: np.ndarray
    residual: np.ndarray
    inside: np.ndarray

    @property
    def distance(self):
        """Signed normal distance n . (x - S) (positive outside the body)."""
        return np.einsum("ij,ij->i", self.normal, self.residual)

    def subset(self, mask):
        return Projection(*(getattr(self, f)[mask] for f in self.__dataclass_fields__))


def radial_params(shape, X):
    """Face parameters of points from the reference frame (radial / planar map)."""
    return shape.frame.params(X)


def _seed(shape, X, n_per_side=None):
    """Nearest-sample start values (face, s, t) from a k-d tree on the surface."""
    g = n_per_side or int(shape.degree.max()) + 2
    c = (np.arange(g) + 0.5) / g
    uu, vv = np.meshgrid(c, c, indexing="ij")
    leaf = np.repeat(np.arange(shape.n_leaves), g * g)
    u, v = np.tile(uu.ravel(), shape.n_leaves), np.tile(vv.ravel(), shape.n_leaves)
    S = shape.evaluate(leaf, u, v)["S"]
    _, k = cKDTree(S).query(X)
    return shape.face_params(leaf[k], u[k], v[k])


CHUNK = 8192  # points projected together: bounds the working memory, whatever the cloud size


def project(shape, X, metric=None, init=None, max_iter=30, tol=1e-10, step_max=0.5):
    """
    Foot points of X (m, 3) on `shape`.

    Parameters
    ----------
    shape : BezierShape
    X : ndarray (m, 3)
    metric : ndarray (m, 3, 3), optional
        Inverse covariances (Mahalanobis metric); Euclidean if None.
    init : tuple (face, s, t), optional
        Start values; nearest surface sample if None.
    max_iter : int
        Newton iterations.
    tol : float
        Convergence on the step, in local patch units.
    step_max : float
        Largest step per iteration, in local patch units (a trust region).

    Returns
    -------
    Projection
    """
    X = np.asarray(X, dtype=float)
    face, s, t = _seed(shape, X) if init is None else (np.array(a, copy=True) for a in init)
    face = face.astype(np.int64)
    if len(X) <= CHUNK:
        return _project_chunk(shape, X, metric, face, s, t, max_iter, tol, step_max)
    parts = [_project_chunk(shape, X[c:c + CHUNK], None if metric is None else metric[c:c + CHUNK],
                            face[c:c + CHUNK], s[c:c + CHUNK], t[c:c + CHUNK], max_iter, tol,
                            step_max)
             for c in range(0, len(X), CHUNK)]
    return Projection(*(np.concatenate([getattr(q, f) for q in parts])
                        for f in Projection.__dataclass_fields__))


def _project_chunk(shape, X, metric, face, s, t, max_iter, tol, step_max):
    """Newton iterations of `project` on one chunk of points (start values given)."""
    active = np.arange(len(X))  # points still iterating
    for _ in range(max_iter):
        if active.size == 0:
            break
        leaf, u, v = shape.locate(face[active], s[active], t[active])
        ev = shape.evaluate(leaf, u, v, order=2)
        r = X[active] - ev["S"]
        if metric is None:
            Wr, WSu, WSv = r, ev["Su"], ev["Sv"]
        else:
            Wm = metric[active]
            Wr = np.einsum("kij,kj->ki", Wm, r)
            WSu = np.einsum("kij,kj->ki", Wm, ev["Su"])
            WSv = np.einsum("kij,kj->ki", Wm, ev["Sv"])
        dot = lambda a, b: np.einsum("ij,ij->i", a, b)
        gu, gv = dot(ev["Su"], Wr), dot(ev["Sv"], Wr)  # minus the gradient of 1/2 r^T W r
        a, b, d = dot(ev["Su"], WSu), dot(ev["Su"], WSv), dot(ev["Sv"], WSv)  # Gauss-Newton
        # full Newton Hessian where it is positive definite, Gauss-Newton elsewhere
        a2, b2, d2 = a - dot(ev["Suu"], Wr), b - dot(ev["Suv"], Wr), d - dot(ev["Svv"], Wr)
        full = (a2 > 0) & (a2 * d2 - b2 * b2 > 1e-12 * a * d)
        a, b, d = np.where(full, a2, a), np.where(full, b2, b), np.where(full, d2, d)
        det = a * d - b * b
        det = np.where(np.abs(det) > 1e-300, det, 1e-300)
        du = (d * gu - b * gv) / det
        dv = (a * gv - b * gu) / det
        step = np.maximum(np.abs(du), np.abs(dv))
        scale = np.minimum(1.0, step_max / np.maximum(step, 1e-300))
        h = shape.leaf_h[leaf]
        s[active] += du * scale * h
        t[active] += dv * scale * h
        face[active], s[active], t[active] = tp.wrap_params(face[active], s[active], t[active], shape.closed)
        active = active[step >= tol]

    leaf, u, v = shape.locate(face, s, t)
    ev = shape.evaluate(leaf, u, v, order=1)
    N = np.cross(ev["Su"], ev["Sv"])
    N /= np.maximum(np.linalg.norm(N, axis=1), 1e-300)[:, None]
    if shape.closed:
        inside = np.ones(len(X), dtype=bool)
    else:
        eps = 1e-9
        inside = (s > eps) & (s < 1 - eps) & (t > eps) & (t < 1 - eps)
    return Projection(face, s, t, leaf, u, v, ev["S"], ev["Su"], ev["Sv"], N, X - ev["S"], inside)
