"""Bernstein bases: partition of unity, derivatives, subdivision and elevation."""

import numpy as np

from bezshape import bernstein as bz


def test_partition_of_unity(rng):
    t = rng.random(50)
    for p in range(1, 8):
        assert np.allclose(bz.bernstein(p, t).sum(axis=1), 1.0, atol=1e-14)


def test_derivatives_match_finite_differences(rng):
    p, u, v, h = 4, rng.random(20), rng.random(20), 1e-6
    B = bz.tensor_basis(p, u, v, order=2)
    Bu = (bz.tensor_basis(p, u + h, v)["B"] - bz.tensor_basis(p, u - h, v)["B"]) / (2 * h)
    Bv = (bz.tensor_basis(p, u, v + h)["B"] - bz.tensor_basis(p, u, v - h)["B"]) / (2 * h)
    assert np.allclose(B["Bu"], Bu, atol=1e-7)
    assert np.allclose(B["Bv"], Bv, atol=1e-7)
    Buv = (bz.tensor_basis(p, u + h, v, 1)["Bv"] - bz.tensor_basis(p, u - h, v, 1)["Bv"]) / (2 * h)
    assert np.allclose(B["Buv"], Buv, atol=1e-6)


def test_restriction_is_exact(rng):
    p, a, b = 5, 0.2, 0.7
    c = rng.normal(size=p + 1)  # a degree-5 curve
    R = bz.restriction_matrix(p, a, b, p)
    t = rng.random(30)
    lhs = bz.bernstein(p, t) @ (R @ c)  # restricted curve on [0, 1]
    rhs = bz.bernstein(p, a + (b - a) * t) @ c
    assert np.allclose(lhs, rhs, atol=1e-13)
    # reversed interval and degree elevation in one step
    R = bz.restriction_matrix(p, b, a, p + 2)
    lhs = bz.bernstein(p + 2, t) @ (R @ c)
    rhs = bz.bernstein(p, b + (a - b) * t) @ c
    assert np.allclose(lhs, rhs, atol=1e-13)


def test_elevation_is_exact(rng):
    p, c, t = 3, rng.normal(size=4), rng.random(30)
    E = bz.elevation_matrix(p, p + 2)
    assert np.allclose(bz.bernstein(p + 2, t) @ (E @ c), bz.bernstein(p, t) @ c, atol=1e-14)
