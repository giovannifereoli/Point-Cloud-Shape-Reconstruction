"""
Shared set-up of the example scripts: paths, the Itokawa truth and survey, metrics.

The examples run from anywhere: the repository root is put on sys.path so that
`bezshape` and `figstyle` import without installation.
"""

import json
import logging
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import matplotlib  # noqa: E402

matplotlib.use("Agg")  # the examples only write files
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)  # CMU weight notices

import numpy as np  # noqa: E402

import bezshape as bs  # noqa: E402
from bezshape import simulate as sim  # noqa: E402

DATA = os.path.join(ROOT, "data")
RESULTS = os.path.join(ROOT, "results")
FIGS = os.path.join(RESULTS, "figures")
CACHE = os.path.join(RESULTS, "cache")  # intermediate models (git-ignored)
for d in (FIGS, CACHE):
    os.makedirs(d, exist_ok=True)

# printed widths [in] (new-aiaa journal text width, as in the paper)
import figstyle as FIG  # noqa: E402

HALF = 0.49 * FIG.AIAA_TW
WIDE = 0.62 * FIG.AIAA_TW
FULL = FIG.AIAA_TW

# ---------------------------------------------------------------------------
# Itokawa truth and global survey (the set-up of Table 1 of the paper)
# ---------------------------------------------------------------------------
ITOKAWA = dict(
    file="Itokawa.obj",  # Hayabusa-era shape model, 49 152 facets, km
    n_obs=40,  # observer stations on a sphere (Fibonacci lattice)
    range_m=2500.0,  # observer distance from the centre of mass [m]
    sigma_range=0.5,  # lidar range noise 1-sigma [m]
    sigma_angle=1.0e-4,  # pointing noise 1-sigma [rad]
    n_points=60000,  # returned points
    seed=1,
)


def itokawa():
    """Truth mesh of Itokawa in metres, centred on its centre of mass."""
    return sim.TriangleMesh.load(os.path.join(DATA, ITOKAWA["file"]), scale=1000.0).centered()


def itokawa_survey(body=None, **over):
    """Simulated global lidar survey of Itokawa: (PointCloud, truth dict)."""
    cfg = {**ITOKAWA, **over}
    body = body or itokawa()
    lidar = sim.Lidar(sigma_range=cfg["sigma_range"], sigma_angle=cfg["sigma_angle"])
    return sim.simulate_scan(body, sim.sphere_positions(cfg["n_obs"], cfg["range_m"]), lidar,
                             cfg["n_points"], seed=cfg["seed"])


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def truth_samples(body, n=30000, seed=5):
    """Area-uniform points and smooth normals of the truth surface."""
    P, N, _ = body.sample(n, np.random.default_rng(seed))
    return P, N


def truth_errors(shape, P, N=None):
    """
    Distance from truth samples P to the model (the shape error), and the angle between
    the model normal and the truth normal N at the foot points.
    """
    pr = bs.project(shape, P)
    out = {"dist": np.abs(pr.distance)}
    if N is not None:
        c = np.clip(np.einsum("ij,ij->i", pr.normal, N), -1.0, 1.0)
        out["angle"] = np.degrees(np.arccos(c))
    return out


def summarize(err):
    d = err["dist"]
    s = {"err_rms": float(np.sqrt(np.mean(d**2))), "err_p99": float(np.percentile(d, 99)),
         "err_max": float(d.max())}
    if "angle" in err:
        a = err["angle"]
        s.update(ang_median=float(np.median(a)), ang_p99=float(np.percentile(a, 99)))
    return s


def save_json(name, obj):
    """Write metrics to results/<name>.json (numbers rounded for readability)."""

    def clean(o):
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, (np.floating, float)):
            return float(f"{float(o):.6g}")
        if isinstance(o, np.integer):
            return int(o)
        return o

    path = os.path.join(RESULTS, f"{name}.json")
    with open(path, "w") as f:
        json.dump(clean(obj), f, indent=1)
    return path


def load_json(name):
    with open(os.path.join(RESULTS, f"{name}.json")) as f:
        return json.load(f)


class Timer:
    """Context manager measuring wall time: `with Timer() as t: ...; t.seconds`."""

    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.seconds = time.perf_counter() - self.t0


def fig_path(name):
    return os.path.join(FIGS, name)
