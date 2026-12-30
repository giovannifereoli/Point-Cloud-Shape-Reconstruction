"""Patch layout, exact C0 basis, hp-refinement, meshes and integrals."""

import numpy as np

import bezshape as bs


def test_ellipsoid_is_c0_and_watertight():
    a = (3.0, 2.0, 1.0)
    s = bs.BezierShape.ellipsoid(a, n_root=2, degree=4)
    s.make_c0()
    d = bs.continuity_defects(s, n=7, exclude_corners=False)
    assert d["gap"].max() < 1e-12
    V, F = s.tessellate(24)
    # closed 2-manifold of genus 0: V - E + F = 2
    E = np.unique(np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1), axis=0)
    assert len(V) - len(E) + len(F) == 2
    mp = s.mass_properties()
    assert abs(mp["volume"] / (4.0 / 3.0 * np.pi * np.prod(a)) - 1.0) < 1e-3


def test_refinement_does_not_change_the_surface(rng):
    s = bs.BezierShape.ellipsoid((2.0, 1.5, 1.0), n_root=2, degree=3)
    s.make_c0()
    ref = s.copy()
    s.refine([0, 5, 7])
    s.elevate([1, 2], by=2)
    face = rng.integers(0, 6, 400)
    st = rng.random((400, 2))
    A = s.evaluate_params(face, st[:, 0], st[:, 1])["S"]
    B = ref.evaluate_params(face, st[:, 0], st[:, 1])["S"]
    assert np.abs(A - B).max() < 1e-12
    # still exactly C0 with hanging nodes and mixed degrees: x lies in the range of Z
    basis = s.c0_basis()
    x = s.get_cp()
    assert np.abs(basis.Z @ x[basis.rep] - x).max() < 1e-12


def test_degree_conflicts_are_resolved():
    s = bs.BezierShape.ellipsoid(n_root=2, degree=3)
    s.elevate([0], degree=5)
    s.refine(s.neighbours([0], ring=1)[1:])  # finer leaves next to the degree-5 leaf
    for c in s.contacts():
        if c.size_a != c.size_b:
            fine, coarse = (c.leaf_a, c.leaf_b) if c.size_a < c.size_b else (c.leaf_b, c.leaf_a)
            assert s.degree[fine] >= s.degree[coarse]


def test_save_and_load(tmp_path):
    s = bs.BezierShape.ellipsoid(n_root=2, degree=3)
    s.refine([3])
    s.init_albedo(0.2)
    path = tmp_path / "model.npz"
    s.save(path)
    t = bs.BezierShape.load(path)
    assert np.array_equal(t.keys, s.keys)
    assert np.allclose(t.get_cp(), s.get_cp())
    assert np.allclose(t.get_albedo(), s.get_albedo())


def test_open_plane_topology(rng):
    x, y = rng.uniform(-10.0, 10.0, (2, 3000))
    z = 0.3 * np.sin(0.3 * x) + 0.1 * y
    cloud = bs.PointCloud(np.c_[x, y, z], sigma=0.01)
    s = bs.BezierShape.from_cloud(cloud, n_root=3, degree=3, topology="plane", up=[0, 0, 1])
    assert not s.closed and s.n_leaves == 9
    res = bs.fit(s, cloud, continuity="G1", iterations=10)
    assert res.rms < 1.3
    assert bs.continuity_defects(s)["angle"].max() < 1e-4
