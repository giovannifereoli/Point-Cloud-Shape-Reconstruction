"""
Simulation of point clouds and photometric images of a known (truth) body.

Pipeline
--------
1. Truth body: a closed triangle mesh, read from an OBJ shape model (`TriangleMesh.load`)
   or built analytically (`lumpy_body`: an ellipsoid with hills and craters).
2. Observation geometry: spacecraft positions in the body-fixed frame
   (`sphere_positions` for global mapping, `cap_positions` for a local campaign over
   one region, or any (n, 3) array).
3. Sensor model: the covariance of a measured point given its line of sight and range
   (`Lidar`: range noise along the line of sight, pointing noise across it;
   `Stereo`: depth noise growing with range squared). Anisotropic by construction.
4. Measurement: area-uniform samples of the truth surface, kept where an observer sees
   them (facing, within incidence and range limits, and not occluded: a z-buffer per
   observer), perturbed with noise drawn from their covariance, plus optional gross
   outliers. Returns a `PointCloud` with the per-point covariances.
5. Photometry (`simulate_photometry`): I/F of lit, visible surface points for a set of
   (Sun, camera) directions, from a reflectance law and an albedo field.

Visibility uses point splatting into a z-buffer: dense occluder samples of the mesh
are projected into a pixel grid (perspective for a finite observer, orthographic for
a direction such as the Sun); a point is visible when it is not deeper than the
nearest occluder in its pixel by more than a tolerance.
"""

from dataclasses import dataclass

import numpy as np

from .cloud import PointCloud, load_obj
from .photometry import LunarLambert, PhotometricData

__all__ = [
    "TriangleMesh",
    "lumpy_body",
    "sphere_positions",
    "cap_positions",
    "Lidar",
    "Stereo",
    "simulate_scan",
    "simulate_photometry",
]


# ---------------------------------------------------------------------------
# Truth bodies
# ---------------------------------------------------------------------------
class TriangleMesh:
    """
    Closed, outward-oriented triangle mesh (the truth body of a simulation).

    Coincident vertices are welded on construction (shape models often duplicate
    vertices along texture seams).
    """

    def __init__(self, V, F, weld=True):
        V = np.asarray(V, dtype=float)
        F = np.asarray(F, dtype=np.int64)
        if weld:
            V, inv = np.unique(np.round(V, 12), axis=0, return_inverse=True)
            F = inv.ravel()[F]
            F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 2] != F[:, 0])]
        self.V, self.F = V, F
        tri = V[F]
        cr = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        if np.einsum("ij,ij->", tri[:, 0], cr) < 0:  # signed volume < 0: inward winding
            self.F = F[:, ::-1].copy()
            cr = -cr
        self.areas = 0.5 * np.linalg.norm(cr, axis=1)
        self.face_normals = cr / (2.0 * self.areas[:, None])
        # area-weighted vertex normals for smooth (interpolated) truth normals
        vn = np.zeros_like(V)
        for k in range(3):
            np.add.at(vn, self.F[:, k], cr)
        self.vertex_normals = vn / np.linalg.norm(vn, axis=1)[:, None]

    @classmethod
    def load(cls, path, scale=1.0):
        """Read an OBJ shape model (coordinates multiplied by `scale`)."""
        V, F = load_obj(path)
        return cls(scale * V, F)

    @property
    def area(self):
        return float(self.areas.sum())

    @property
    def volume(self):
        tri = self.V[self.F]
        return float(np.einsum("ij,ij->", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])) / 6.0)

    @property
    def euler_characteristic(self):
        E = np.unique(np.sort(np.concatenate([self.F[:, [0, 1]], self.F[:, [1, 2]],
                                              self.F[:, [2, 0]]]), axis=1), axis=0)
        return len(self.V) - len(E) + len(self.F)

    def centroid(self):
        """Centre of volume (uniform density)."""
        tri = self.V[self.F]
        v6 = np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2]))
        return (v6[:, None] * tri.sum(axis=1)).sum(axis=0) / (4.0 * v6.sum())

    def centered(self):
        """Copy translated so that the centre of volume is the origin."""
        return TriangleMesh(self.V - self.centroid(), self.F, weld=False)

    def sample(self, n, rng, faces=None):
        """
        Area-uniform random surface points.

        Returns points (n, 3), smooth normals (n, 3) and face indices (n,). `faces`
        restricts the sampling to a subset of triangles.
        """
        cand = np.arange(len(self.F)) if faces is None else np.asarray(faces)
        w = self.areas[cand] / self.areas[cand].sum()
        f = cand[rng.choice(len(cand), size=n, p=w)]
        r1, r2 = np.sqrt(rng.random(n)), rng.random(n)
        b = np.stack([1.0 - r1, r1 * (1.0 - r2), r1 * r2], axis=1)  # barycentric weights
        tri = self.F[f]
        P = np.einsum("ik,ikj->ij", b, self.V[tri])
        N = np.einsum("ik,ikj->ij", b, self.vertex_normals[tri])
        return P, N / np.linalg.norm(N, axis=1)[:, None], f

    def faces_in_cap(self, direction, half_angle_deg):
        """Triangles whose centroid direction lies within a cone around `direction`."""
        d = np.asarray(direction, float) / np.linalg.norm(direction)
        c = self.V[self.F].mean(axis=1)
        c /= np.linalg.norm(c, axis=1)[:, None]
        return np.flatnonzero(c @ d >= np.cos(np.radians(half_angle_deg)))


def lumpy_body(axes=(1.0, 0.72, 0.56), n_features=40, amplitude=0.06, resolution=96, seed=3):
    """
    Analytic star-shaped test body: an ellipsoid with Gaussian hills and craters.

    r(d) = |diag(axes) d| (1 + sum_k a_k exp(-(1 - d.c_k) / w_k^2)), triangulated on a
    cubed-sphere grid of `resolution` cells per face side.
    """
    from . import topology as tp

    rng = np.random.default_rng(seed)
    centres = rng.normal(size=(n_features, 3))
    centres /= np.linalg.norm(centres, axis=1)[:, None]
    widths = rng.uniform(0.08, 0.35, n_features)
    amps = amplitude * rng.uniform(-1.0, 1.0, n_features) * (widths / 0.35) ** 0.5

    def radius(d):
        bump = np.exp(-(1.0 - d @ centres.T) / widths**2) @ amps
        return np.linalg.norm(d * np.asarray(axes), axis=1) * (1.0 + bump)

    m = resolution
    a, b = np.meshgrid(np.arange(m + 1), np.arange(m + 1), indexing="ij")
    a, b = a.ravel(), b.ravel()
    lat, dirs, tris = [], [], []
    for f in range(6):
        lat.append(tp.FACE_ORIGIN[f] * m + a[:, None] * tp.FACE_U[f] + b[:, None] * tp.FACE_V[f])
        dirs.append(tp.params_to_direction(np.full(a.size, f), a / m, b / m))
        g = f * (m + 1) ** 2 + (a * (m + 1) + b).reshape(m + 1, m + 1)
        v00, v10, v11, v01 = g[:-1, :-1], g[1:, :-1], g[1:, 1:], g[:-1, 1:]
        tris += [np.stack([v00, v10, v11], -1).reshape(-1, 3), np.stack([v00, v11, v01], -1).reshape(-1, 3)]
    _, first, inv = np.unique(np.concatenate(lat), axis=0, return_index=True, return_inverse=True)
    d = np.concatenate(dirs)[first]
    V = d * radius(d)[:, None]
    return TriangleMesh(V, inv.ravel()[np.concatenate(tris)], weld=False)


# ---------------------------------------------------------------------------
# Observation geometry
# ---------------------------------------------------------------------------
def sphere_positions(n, radius):
    """n observer positions spread evenly over a sphere (Fibonacci lattice)."""
    k = np.arange(n) + 0.5
    z = 1.0 - 2.0 * k / n
    phi = np.pi * (1.0 + 5**0.5) * k
    r = np.sqrt(1.0 - z**2)
    return radius * np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=1)


def cap_positions(n, radius, direction, half_angle_deg, seed=0):
    """n observer positions within a cone around `direction` (a local campaign)."""
    rng = np.random.default_rng(seed)
    d = np.asarray(direction, float) / np.linalg.norm(direction)
    e1 = np.cross(d, [0.0, 0.0, 1.0] if abs(d[2]) < 0.9 else [1.0, 0.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(d, e1)
    cos_max = np.cos(np.radians(half_angle_deg))
    ct = 1.0 - rng.random(n) * (1.0 - cos_max)
    st = np.sqrt(1.0 - ct**2)
    ph = 2.0 * np.pi * rng.random(n)
    return radius * (ct[:, None] * d + st[:, None] * (np.cos(ph)[:, None] * e1 + np.sin(ph)[:, None] * e2))


# ---------------------------------------------------------------------------
# Sensors: covariance of a measured point
# ---------------------------------------------------------------------------
@dataclass
class Lidar:
    """
    Laser altimeter / scanning lidar.

    Covariance  sigma_range^2 l l^T + (range sigma_angle)^2 (I - l l^T), l the line of
    sight: range noise along the beam, pointing (knowledge) noise across it.
    """

    sigma_range: float
    sigma_angle: float  # [rad]
    max_incidence_deg: float = 70.0
    max_range: float = np.inf

    def covariance(self, los, rng_dist):
        L = los[:, :, None] * los[:, None, :]
        cross = (rng_dist * self.sigma_angle) ** 2
        return self.sigma_range**2 * L + cross[:, None, None] * (np.eye(3) - L)


@dataclass
class Stereo:
    """
    Stereo photogrammetry (or SPC-like) points.

    Depth 1-sigma grows with range squared, sigma_z = k_depth range^2 (k_depth = pixel
    disparity noise / (focal length x baseline)); lateral 1-sigma = range sigma_angle.
    """

    k_depth: float
    sigma_angle: float
    max_incidence_deg: float = 60.0
    max_range: float = np.inf

    def covariance(self, los, rng_dist):
        L = los[:, :, None] * los[:, None, :]
        depth = (self.k_depth * rng_dist**2) ** 2
        cross = (rng_dist * self.sigma_angle) ** 2
        return depth[:, None, None] * L + cross[:, None, None] * (np.eye(3) - L)


# ---------------------------------------------------------------------------
# Visibility
# ---------------------------------------------------------------------------
def _frame(d):
    d = d / np.linalg.norm(d)
    e1 = np.cross(d, [0.0, 0.0, 1.0] if abs(d[2]) < 0.9 else [1.0, 0.0, 0.0])
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(d, e1), d


def _visible(points, normals, occluders, spacing, origin=None, direction=None):
    """
    Z-buffer visibility of `points` given dense `occluders` samples of the body.

    Either a finite observer `origin` (perspective) or a unit `direction` towards an
    observer at infinity (orthographic, e.g. the Sun). `spacing` is the mean occluder
    sample spacing; pixels are 2 spacings wide. The depth tolerance is the depth range
    a surface inclined like the point spans within one pixel, plus one spacing.
    """
    if origin is not None:
        e1, e2, e3 = _frame(-np.asarray(origin, float))  # boresight towards the body
        rel_o = occluders - origin
        rel_p = points - origin
        dep_o, dep_p = rel_o @ e3, rel_p @ e3
        # gnomonic image coordinates, pixels scaled to 2 spacings at each depth
        pix = 2.0 * spacing / max(np.median(dep_o), 1e-12)
        io = np.floor(np.stack([rel_o @ e1, rel_o @ e2], 1) / dep_o[:, None] / pix).astype(np.int64)
        ip = np.floor(np.stack([rel_p @ e1, rel_p @ e2], 1) / dep_p[:, None] / pix).astype(np.int64)
        dist_o, dist_p = np.linalg.norm(rel_o, axis=1), np.linalg.norm(rel_p, axis=1)
    else:
        e1, e2, e3 = _frame(-np.asarray(direction, float))  # looking along -direction
        pix = 2.0 * spacing
        io = np.floor(np.stack([occluders @ e1, occluders @ e2], 1) / pix).astype(np.int64)
        ip = np.floor(np.stack([points @ e1, points @ e2], 1) / pix).astype(np.int64)
        dist_o, dist_p = occluders @ e3, points @ e3
    los = points - origin if origin is not None else np.broadcast_to(e3, points.shape)
    cos_i = np.abs(np.einsum("ij,ij->i", normals, los)) / np.linalg.norm(los, axis=1)
    tol = spacing * (1.0 + 2.0 * np.minimum(np.sqrt(1.0 - cos_i**2) / np.maximum(cos_i, 1e-3), 5.0))
    lo = np.minimum(io.min(axis=0), ip.min(axis=0))
    io -= lo
    ip -= lo
    W = int(max(io[:, 1].max(), ip[:, 1].max())) + 1
    H = int(max(io[:, 0].max(), ip[:, 0].max())) + 1
    zbuf = np.full(H * W, np.inf)
    np.minimum.at(zbuf, io[:, 0] * W + io[:, 1], dist_o)
    return dist_p <= zbuf[ip[:, 0] * W + ip[:, 1]] + tol


# ---------------------------------------------------------------------------
# Point-cloud simulation
# ---------------------------------------------------------------------------
def simulate_scan(mesh, observers, sensor, n_points, seed=0, faces=None,
                  outlier_fraction=0.0, outlier_sigma=None, n_occluders=None, two_sided=False):
    """
    Simulated point cloud of `mesh` measured from `observers` with `sensor`.

    Parameters
    ----------
    mesh : TriangleMesh
        Truth body.
    observers : ndarray (n_obs, 3)
        Observer positions (body-fixed).
    sensor : Lidar or Stereo
        Covariance model.
    n_points : int
        Number of surface samples drawn (points never seen are dropped).
    faces : array_like, optional
        Restrict the samples to these triangles (a local campaign).
    outlier_fraction : float
        Fraction of points displaced by a gross error along the line of sight.
    outlier_sigma : float, optional
        1-sigma of the gross errors (default 30 times the median range sigma).
    n_occluders : int, optional
        Occluder samples for the z-buffer (default max(4 n_points, 200 000)).
    two_sided : bool
        Ignore the facet orientation in the facing test (open terrain models, whose
        winding is often inconsistent); occlusion still hides what lies behind.

    Returns
    -------
    cloud : PointCloud
        Noisy points with their covariances.
    truth : dict
        'points', 'normals', 'observer' (index), 'outlier' (bool) per cloud point.
    """
    rng = np.random.default_rng(seed)
    observers = np.atleast_2d(np.asarray(observers, dtype=float))
    P, N, _ = mesh.sample(n_points, rng, faces)
    n_occ = n_occluders or max(4 * n_points, 200_000)
    occ, _, _ = mesh.sample(n_occ, rng)
    spacing = np.sqrt(mesh.area / n_occ)

    # Which observers see each point: facing, incidence, range, not occluded
    cos_max = np.cos(np.radians(sensor.max_incidence_deg))
    seen = np.zeros((len(observers), len(P)), dtype=bool)
    for k, O in enumerate(observers):
        rel = O - P
        dist = np.linalg.norm(rel, axis=1)
        cos_i = np.einsum("ij,ij->i", N, rel) / dist
        if two_sided:
            cos_i = np.abs(cos_i)
        ok = (cos_i >= cos_max) & (dist <= sensor.max_range)
        if np.any(ok):
            ok[ok] = _visible(P[ok], N[ok], occ, spacing, origin=O)
        seen[k] = ok
    keep = seen.any(axis=0)
    P, N, seen = P[keep], N[keep], seen[:, keep]

    # One random observer among those that see the point
    r = rng.random(seen.shape) * seen
    obs = np.argmax(r, axis=0)
    los = P - observers[obs]
    dist = np.linalg.norm(los, axis=1)
    los /= dist[:, None]
    cov = sensor.covariance(los, dist)

    # Noise drawn from each covariance
    Lc = np.linalg.cholesky(cov)
    X = P + np.einsum("kij,kj->ki", Lc, rng.normal(size=P.shape))

    out = rng.random(len(P)) < outlier_fraction
    if np.any(out):
        s_out = outlier_sigma or 30.0 * np.median(np.sqrt(np.einsum("ki,kij,kj->k", los, cov, los)))
        X[out] += (s_out * rng.normal(size=out.sum()))[:, None] * los[out]
    truth = {"points": P, "normals": N, "observer": obs, "outlier": out}
    return PointCloud(X, cov), truth


def simulate_photometry(mesh, albedo, suns, cameras, n_per_image, sigma_rel=0.01,
                        model=None, seed=0, n_occluders=None, min_cos=0.1):
    """
    Simulated reflectance observations of `mesh`.

    Parameters
    ----------
    mesh : TriangleMesh
        Truth body (smooth vertex normals are interpolated).
    albedo : callable
        Truth albedo albedo(points (m, 3)) -> (m,).
    suns, cameras : ndarray (n_img, 3)
        Directions towards the Sun and the camera for each image (far field).
    n_per_image : int
        Surface samples drawn per image (lit and visible ones are kept).
    sigma_rel : float
        Relative 1-sigma noise of I/F.
    model : reflectance law (default LunarLambert()).

    Returns
    -------
    data : PhotometricData
    truth : dict with 'normals', 'albedo', 'image'.
    """
    rng = np.random.default_rng(seed)
    model = model or LunarLambert()
    n_occ = n_occluders or max(4 * n_per_image, 200_000)
    occ, _, _ = mesh.sample(n_occ, rng)
    spacing = np.sqrt(mesh.area / n_occ)
    pts, sun, cam, nrm, img = [], [], [], [], []
    for k, (s, c) in enumerate(zip(np.atleast_2d(suns), np.atleast_2d(cameras))):
        s, c = s / np.linalg.norm(s), c / np.linalg.norm(c)
        P, N, _ = mesh.sample(n_per_image, rng)
        ok = (N @ s > min_cos) & (N @ c > min_cos)
        ok[ok] = _visible(P[ok], N[ok], occ, spacing, direction=s)  # not in a cast shadow
        ok[ok] = _visible(P[ok], N[ok], occ, spacing, direction=c)  # not hidden from the camera
        pts.append(P[ok]); nrm.append(N[ok]); img.append(np.full(ok.sum(), k))
        sun.append(np.broadcast_to(s, (ok.sum(), 3))); cam.append(np.broadcast_to(c, (ok.sum(), 3)))
    P, N = np.concatenate(pts), np.concatenate(nrm)
    S, C = np.concatenate(sun), np.concatenate(cam)
    A = albedo(P)
    phase = np.arccos(np.clip(np.einsum("ij,ij->i", S, C), -1.0, 1.0))
    R, _, _ = model(np.einsum("ij,ij->i", N, S), np.einsum("ij,ij->i", N, C), phase)
    I_true = A * R
    sig = sigma_rel * I_true
    I = I_true + sig * rng.normal(size=len(P))
    data = PhotometricData(P, S, C, I, sig, model, min_cos=0.05)
    return data, {"normals": N, "albedo": A, "image": np.concatenate(img)}
