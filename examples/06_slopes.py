"""
Gravity and surface slopes of the fitted Itokawa model.

Uses the G1 model of 02_itokawa_global.py (results/cache/itokawa_G1.npz; it is fitted
here if missing). Constant-density polyhedron gravity of the tessellated model
(Werner and Scheeres) plus the centrifugal term of the 12.13 h spin about z. The
truth slope at the same places uses the truth-mesh normal (smooth, vertex-
interpolated) under the same acceleration, so the difference isolates the error of
the fitted normals.

Writes
------
results/slopes.json
results/figures/itokawa_slopes.pdf       slope map on the model
results/figures/itokawa_slope_error.pdf  slope distribution, model against truth
"""

import os

import matplotlib as mpl
import numpy as np

from common import CACHE, HALF, Timer, bs, fig_path, itokawa, itokawa_survey, save_json

import figstyle as FIG
from bezshape import plotting as BP
from bezshape.gravity import surface_slopes

DENSITY = 1900.0  # bulk density [kg m^-3]
PERIOD_H = 12.13  # rotation period [h]
M_TESS = 40  # tessellation cells per face side for the gravity computation


def main():
    body = itokawa()
    path = os.path.join(CACHE, "itokawa_G1.npz")
    if os.path.exists(path):
        shape = bs.BezierShape.load(path)
    else:
        cloud, _ = itokawa_survey(body)
        shape = bs.BezierShape.from_cloud(cloud, n_root=8, degree=4)
        bs.fit(shape, cloud, continuity="G1", iterations=25)

    with Timer() as t:
        out = surface_slopes(shape, DENSITY, period_hours=PERIOD_H, m=M_TESS)
    acc = out["acc"]
    g = np.linalg.norm(acc, axis=1)
    # truth slope: truth normal at the closest truth point, same acceleration
    from scipy.spatial import cKDTree

    P, N, _ = body.sample(400000, np.random.default_rng(3))
    near = cKDTree(P).query(out["centres"])[1]
    cos_t = -np.einsum("ij,ij->i", N[near], acc) / g
    slope_truth = np.degrees(np.arccos(np.clip(cos_t, -1.0, 1.0)))
    err = out["slope"] - slope_truth
    stats = {
        "density": DENSITY, "period_h": PERIOD_H, "n_triangles": len(out["F"]),
        "seconds": t.seconds, "mass_kg": out["mass"],
        "g_min": float(g.min()), "g_max": float(g.max()),
        "slope_mean": float(out["slope"].mean()), "slope_p99": float(np.percentile(out["slope"], 99)),
        "slope_truth_mean": float(slope_truth.mean()),
        "slope_err_rms": float(np.sqrt(np.mean(err**2))),
        "slope_err_median_abs": float(np.median(np.abs(err))),
    }
    save_json("slopes", stats)
    print(f"mass {out['mass']:.4g} kg, |g| {g.min():.3g}..{g.max():.3g} m/s^2, mean slope "
          f"{stats['slope_mean']:.1f} deg (truth {stats['slope_truth_mean']:.1f}), slope error RMS "
          f"{stats['slope_err_rms']:.2f} deg ({t.seconds:.0f} s)")

    # --- figures ----------------------------------------------------------------
    BP.shape_scene(fig_path("itokawa_slopes.pdf"), shape, HALF, field=out["slope"],
                   mesh=(out["V"], out["F"]), norm=mpl.colors.Normalize(0.0, 45.0),
                   cmap=FIG.CMAP_SEQ, label="Slope  [deg]", outlines=False)
    BP.histograms(fig_path("itokawa_slope_error.pdf"),
                  {"Truth": ("Truth", slope_truth), "G$^1$ Model": ("G1", out["slope"])},
                  HALF, "Slope  [deg]", bins=45)


if __name__ == "__main__":
    main()
