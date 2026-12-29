"""Point clouds, projection, photometric Jacobians, gravity and slopes."""

import numpy as np
import pytest

import bezshape as bs
from bezshape import photometry as ph
from bezshape.gravity import G, polyhedron_gravity, surface_slopes


def test_covariance_formats():
    n = 4
    X = np.zeros((n, 3))
    for cov in (0.01, np.full(n, 0.01), 0.01 * np.eye(3), np.full((n, 3), 0.01),
                np.broadcast_to(0.01 * np.eye(3), (n, 3, 3))):
        c = bs.PointCloud(X, cov=cov)
        assert c.cov.shape == (n, 3, 3) and np.allclose(c.cov, 0.01 * np.eye(3))
    assert np.allclose(bs.PointCloud(X, sigma=0.1).sigma_iso, 0.1)
    with pytest.raises(ValueError):
        bs.PointCloud(X, cov=np.ones((2, 2)))


def test_projection_recovers_surface_points(rng):
    s = bs.BezierShape.ellipsoid((3.0, 2.0, 1.5), n_root=2, degree=4)
    s.make_c0()
    leaf = rng.integers(0, s.n_leaves, 300)
    u, v = rng.random((2, 300))
    ev = s.evaluate(leaf, u, v, order=1)
    n = np.cross(ev["Su"], ev["Sv"])
    n /= np.linalg.norm(n, axis=1)[:, None]
    off = rng.uniform(-0.1, 0.1, 300)
    pr = bs.project(s, ev["S"] + off[:, None] * n)
    assert np.allclose(pr.distance, off, atol=1e-8)  # signed distance along the normal
    assert np.allclose(pr.S, ev["S"], atol=1e-7)


@pytest.mark.parametrize("model", [ph.Lambert(), ph.LommelSeeliger(), ph.LunarLambert()])
def test_photometric_jacobian_matches_finite_differences(rng, model):
    s = bs.BezierShape.ellipsoid((2.0, 1.5, 1.0), n_root=1, degree=3)
    s.make_c0()
    s.init_albedo(0.1)
    m = 40
    leaf = np.zeros(m, dtype=int)
    u, v = rng.uniform(0.2, 0.8, (2, m))
    ev = s.evaluate(leaf, u, v, order=1)
    nrm = np.cross(ev["Su"], ev["Sv"])
    nrm /= np.linalg.norm(nrm, axis=1)[:, None]
    sun = nrm + 0.2 * rng.normal(size=(m, 3))  # lit and visible: mu0, mu well above 0
    cam = nrm + 0.2 * rng.normal(size=(m, 3))
    data = ph.PhotometricData(ev["S"], sun, cam, np.ones(m), 0.01, model)
    terms = ph.photometric_terms(s, data, leaf, u, v)
    assert terms["valid"].all()
    p = int(s.degree[0])
    Jg, Ja = ph.jacobian_rows(p, u, v, terms, np.arange(m))
    x0, h = s.get_cp(), 1e-6
    nb = (p + 1) ** 2
    for col in rng.choice(3 * nb, 8, replace=False):  # control point a, coordinate c
        x = x0.copy()
        x[s.offset[0] + col // 3, col % 3] += h
        s.set_cp(x)
        Ip = ph.photometric_terms(s, data, leaf, u, v)["pred"]
        x[s.offset[0] + col // 3, col % 3] -= 2 * h
        s.set_cp(x)
        Im = ph.photometric_terms(s, data, leaf, u, v)["pred"]
        s.set_cp(x0)
        assert np.allclose(Jg[:, col], (Ip - Im) / (2 * h), atol=1e-6)
    assert np.allclose(Ja.sum(axis=1), terms["R"])  # dI/dA summed over the basis = R


def test_polyhedron_gravity_of_a_sphere():
    R, rho = 1000.0, 2000.0
    s = bs.BezierShape.ellipsoid((R, R, R), n_root=2, degree=4)
    s.make_c0()
    V, F = s.tessellate(48)
    M = rho * 4.0 / 3.0 * np.pi * R**3
    pts = np.array([[1500.0, 0, 0], [0, 0, 3000.0], [0.0, 300.0, 0]])
    g = polyhedron_gravity(V, F, pts, rho)
    r = np.linalg.norm(pts, axis=1)
    expect = np.where(r > R, G * M / r**2, G * M * r / R**3)  # outside / inside
    assert np.allclose(np.linalg.norm(g, axis=1), expect, rtol=2e-3)
    assert np.all(np.einsum("ij,ij->i", g, pts) < 0)  # attractive


def test_slopes_of_a_sphere_vanish():
    s = bs.BezierShape.ellipsoid((500.0, 500.0, 500.0), n_root=2, degree=4)
    s.make_c0()
    out = surface_slopes(s, density=2000.0, m=16)
    # without rotation gravity is radial, so the slope is the tilt of each facet
    # against the radial direction (faceting of the tessellation), to ~0.1 deg
    c = out["centres"] / np.linalg.norm(out["centres"], axis=1)[:, None]
    tilt = np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", out["normals"], c), -1, 1)))
    assert np.percentile(np.abs(out["slope"] - tilt), 99) < 0.3
    spin = surface_slopes(s, density=2000.0, m=16, period_hours=6.0)
    assert spin["slope"].max() > out["slope"].max()  # the centrifugal term tilts gravity
