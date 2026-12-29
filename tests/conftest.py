"""Shared fixtures: a small analytic body and a simulated scan of it (fast)."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import bezshape as bs  # noqa: E402
from bezshape import simulate as sim  # noqa: E402


@pytest.fixture(scope="session")
def body():
    """Lumpy ellipsoid, about 200 x 140 x 110 m."""
    return sim.lumpy_body(axes=(100.0, 72.0, 56.0), n_features=12, amplitude=0.05,
                          resolution=40, seed=4)


@pytest.fixture(scope="session")
def scan(body):
    """Lidar scan from 20 stations: 6000 points, ~0.2 m noise."""
    lidar = sim.Lidar(sigma_range=0.2, sigma_angle=2e-4)
    return sim.simulate_scan(body, sim.sphere_positions(20, 600.0), lidar, 6000, seed=3,
                             n_occluders=60000)


@pytest.fixture(scope="session")
def fitted(scan):
    """C0 and G1 fits of the scan on a 2 x 2 x 6 bicubic layout."""
    cloud, _ = scan
    out = {}
    for cont in ("C0", "G1"):
        shape = bs.BezierShape.from_cloud(cloud, n_root=2, degree=3)
        res = bs.fit(shape, cloud, continuity=cont, iterations=15)
        out[cont] = (shape, res)
    return out


@pytest.fixture
def rng():
    return np.random.default_rng(0)
