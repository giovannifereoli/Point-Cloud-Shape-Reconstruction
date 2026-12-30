"""Global and local fits: accuracy, continuity, invariance outside a region, outliers."""

import numpy as np

import bezshape as bs
from bezshape import simulate as sim


def test_fit_reaches_the_noise(fitted, body):
    P, _, _ = body.sample(3000, np.random.default_rng(1))
    for cont, (shape, res) in fitted.items():
        assert res.rms < 1.6, cont  # normalised residual close to 1: fit to the noise
        d = np.abs(bs.project(shape, P).distance)
        assert np.sqrt(np.mean(d**2)) < 0.6, cont  # model within ~3 sigma of the truth


def test_continuity_is_exact(fitted):
    d0 = bs.continuity_defects(fitted["C0"][0])
    d1 = bs.continuity_defects(fitted["G1"][0])
    assert d0["gap"].max() < 1e-9 and d1["gap"].max() < 1e-9
    assert d1["angle"].max() < 1e-4  # G1: tangent planes agree [deg]


def test_local_fit_leaves_the_rest_unchanged(fitted, scan):
    cloud, _ = scan
    shape = fitted["G1"][0].copy()
    before = shape.copy()
    sel = cloud.points[:, 2] > 0.6 * cloud.points[:, 2].max()  # data over the +z cap
    shape.refine(shape.leaves_near(cloud.points[sel], ring=0))
    region = shape.leaves_near(cloud.points[sel], ring=1)
    res = bs.fit(shape, cloud, continuity="G1", region=region, iterations=5)
    assert np.isfinite(res.rms)
    # every leaf outside the region is bit-for-bit a leaf of the starting model
    for k in np.setdiff1d(np.arange(shape.n_leaves), region):
        same = np.flatnonzero((before.keys == shape.keys[k]).all(axis=1))
        assert len(same) == 1
        assert np.array_equal(before.ctrl[same[0]], shape.ctrl[k])
    assert bs.continuity_defects(shape)["angle"].max() < 1e-4


def test_robust_fit_rejects_outliers(body):
    lidar = sim.Lidar(sigma_range=0.2, sigma_angle=2e-4)
    cloud, truth = sim.simulate_scan(body, sim.sphere_positions(20, 600.0), lidar, 5000, seed=8,
                                     outlier_fraction=0.03, n_occluders=60000)
    P, _, _ = body.sample(3000, np.random.default_rng(2))
    err = {}
    for robust in (None, "cauchy"):
        s = bs.BezierShape.from_cloud(cloud, n_root=2, degree=3)
        res = bs.fit(s, cloud, robust=robust, iterations=15)
        err[robust] = np.sqrt(np.mean(bs.project(s, P).distance ** 2))
        if robust:
            assert np.median(res.weights[truth["outlier"]]) < 0.2  # gross errors down-weighted
    assert err["cauchy"] < err[None]


def test_normal_sigma_is_below_the_data_noise(fitted):
    shape, res = fitted["C0"]
    leaf = np.arange(shape.n_leaves)
    half = np.full(len(leaf), 0.5)
    sig = bs.normal_sigma(shape, res, leaf, half, half)
    assert np.all(sig > 0) and np.median(sig) < 0.2  # many points per patch: below 0.2 m


def test_adapt_refines_where_the_residuals_are_large(scan):
    cloud, _ = scan
    s = bs.BezierShape.from_cloud(cloud, n_root=1, degree=3)
    res, refined = bs.adapt(s, cloud, threshold=1.5, max_level=2, rounds=2)
    assert len(refined) > 0 and s.n_leaves > 6
    assert bs.continuity_defects(s)["gap"].max() < 1e-9
