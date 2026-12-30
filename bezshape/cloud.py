"""
Point clouds with per-point covariance, and readers for common file formats.
"""

import os

import numpy as np

__all__ = ["PointCloud", "load_obj", "load_points"]


class PointCloud:
    """
    Measured surface points with a 3x3 covariance each.

    Parameters
    ----------
    points : array_like (N, 3)
        Point coordinates.
    cov : array_like, optional
        Covariance in length units squared: a scalar variance, (N,) variances, (3, 3)
        common covariance, (N, 3) diagonal variances, or (N, 3, 3) full covariances.
    sigma : float or array_like (N,), optional
        Isotropic 1-sigma instead of `cov`.

    Without either, every point gets the unit covariance: weights are then only
    relative and the normalised residuals of a fit are not chi-distributed.

    Attributes
    ----------
    points : ndarray (N, 3)
    cov : ndarray (N, 3, 3)
    info : ndarray (N, 3, 3)
        Inverse covariances (information matrices), computed on first use.
    """

    def __init__(self, points, cov=None, sigma=None):
        self.points = np.ascontiguousarray(np.asarray(points, dtype=float).reshape(-1, 3))
        n = len(self.points)
        if cov is None and sigma is not None:
            s = np.broadcast_to(np.asarray(sigma, dtype=float), (n,))
            cov = s**2
        self.cov = _as_cov(cov, n)
        self._info = None

    def __len__(self):
        return len(self.points)

    def __repr__(self):
        s = np.sqrt(np.trace(self.cov, axis1=1, axis2=2) / 3.0)
        return (f"PointCloud({len(self)} points, rms 1-sigma {np.sqrt(np.mean(s**2)):.3g}, "
                f"range {s.min():.3g}..{s.max():.3g})")

    @property
    def info(self):
        if self._info is None:
            self._info = np.linalg.inv(self.cov)
        return self._info

    @property
    def sigma_iso(self):
        """Isotropic-equivalent 1-sigma sqrt(trace(cov) / 3) of each point."""
        return np.sqrt(np.trace(self.cov, axis1=1, axis2=2) / 3.0)

    def subset(self, mask):
        """New cloud with the selected points (boolean mask or indices)."""
        return PointCloud(self.points[mask], self.cov[mask])

    def __add__(self, other):
        """Concatenate two clouds."""
        return PointCloud(np.vstack([self.points, other.points]), np.concatenate([self.cov, other.cov]))

    @classmethod
    def from_file(cls, path, cov=None, sigma=None, scale=1.0):
        """Read points with `load_points` and attach a covariance model."""
        return cls(scale * load_points(path), cov=cov, sigma=sigma)


def _as_cov(cov, n):
    """Broadcast the accepted covariance formats to (n, 3, 3)."""
    if cov is None:
        return np.broadcast_to(np.eye(3), (n, 3, 3)).copy()
    c = np.asarray(cov, dtype=float)
    if c.ndim == 0:
        return np.broadcast_to(c * np.eye(3), (n, 3, 3)).copy()
    if c.shape == (3, 3):
        return np.broadcast_to(c, (n, 3, 3)).copy()
    if c.shape == (n,):
        return c[:, None, None] * np.eye(3)
    if c.shape == (n, 3):
        return c[:, :, None] * np.eye(3)
    if c.shape == (n, 3, 3):
        return 0.5 * (c + np.swapaxes(c, 1, 2))
    raise ValueError(f"cannot interpret covariance of shape {c.shape} for {n} points")


def load_obj(path):
    """
    Vertices and triangles of a Wavefront OBJ file.

    Returns V (n, 3) and F (m, 3) with 0-based indices; polygons are fanned into
    triangles and unused vertices removed.
    """
    V, F = [], []
    with open(path) as fh:
        for line in fh:
            if line.startswith("v "):
                V.append([float(x) for x in line.split()[1:4]])
            elif line.startswith("f "):
                idx = [int(x.split("/")[0]) for x in line.split()[1:]]
                for k in range(1, len(idx) - 1):
                    F.append([idx[0], idx[k], idx[k + 1]])
    V = np.array(V)
    F = np.array(F, dtype=np.int64)
    F = np.where(F > 0, F - 1, F + len(V))  # OBJ indices are 1-based (negative = relative)
    used, F = np.unique(F, return_inverse=True)
    return V[used], F.reshape(-1, 3)


def load_points(path):
    """
    Points (N, 3) from .obj (vertices), .mat (first N x 3 array), .npy, .npz
    ('points' or first array), or text (.txt, .xyz, .csv: first three columns).
    """
    ext = os.path.splitext(path)[1].lower()
    if ext == ".obj":
        return load_obj(path)[0]
    if ext == ".mat":
        from scipy.io import loadmat

        for k, v in loadmat(path).items():
            if not k.startswith("__") and getattr(v, "ndim", 0) == 2 and v.shape[1] == 3:
                return np.asarray(v, dtype=float)
        raise ValueError(f"no N x 3 array in {path}")
    if ext == ".npy":
        return np.load(path)
    if ext == ".npz":
        z = np.load(path)
        return z["points"] if "points" in z.files else z[z.files[0]]
    delim = "," if ext == ".csv" else None
    return np.loadtxt(path, delimiter=delim, usecols=(0, 1, 2))
