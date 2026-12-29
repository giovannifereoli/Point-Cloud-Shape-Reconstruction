"""
Joint geometry + albedo fit of Itokawa from sparse lidar and photometric images.

Data: a sparse, noisy lidar survey (6 000 returns from 12 stations at 3 km, 2 m range
noise, 0.5 mrad pointing noise) and 12 images under different illumination (Sun
directions on a sphere, cameras 15-60 deg of phase away), I/F with 1 % noise from a
lunar-Lambert law and a truth albedo with a bright/dark dichotomy and a dark spot.

The geometry-only fit and the joint fit (stage 1: geometry; stage 2: geometry +
photometry, see `FitOptions.geometry_first`) are compared on the normals and the
albedo map.

Writes
------
results/photometry.json
results/figures/photometry_albedo.pdf   truth, estimate and error of the albedo map
results/figures/photometry_normals.pdf  normal error, geometry-only against joint
"""

import matplotlib as mpl
import numpy as np

from common import (FULL, HALF, Timer, bs, fig_path, itokawa, save_json, sim, summarize,
                    truth_errors, truth_samples)

import figstyle as FIG
from bezshape import plotting as BP

A0 = 0.06  # mean geometric albedo of the truth
SITE = np.array([0.2, 0.55, 0.81]) / np.linalg.norm([0.2, 0.55, 0.81])  # dark spot


def albedo_truth(P):
    """Smooth truth albedo: a +/-20 % dichotomy along x and a 35 % darker spot."""
    d = P / np.linalg.norm(P, axis=1)[:, None]
    return A0 * (1.0 + 0.2 * np.tanh(4.0 * d[:, 0])) * (
        1.0 - 0.35 * np.exp(-np.sum((d - SITE) ** 2, axis=1) / 0.06))


def geometry(n, rng):
    """n Sun directions on a sphere, cameras 15-60 deg of phase away."""
    suns = sim.sphere_positions(n, 1.0)
    cams = []
    for s in suns:
        e = np.cross(s, rng.normal(size=3))
        e /= np.linalg.norm(e)
        ph = np.radians(rng.uniform(15.0, 60.0))
        cams.append(np.cos(ph) * s + np.sin(ph) * e)
    return suns, np.array(cams)


def main():
    rng = np.random.default_rng(11)
    body = itokawa()
    lidar = sim.Lidar(sigma_range=2.0, sigma_angle=5e-4)
    cloud, _ = sim.simulate_scan(body, sim.sphere_positions(12, 3000.0), lidar, 6000, seed=4)
    suns, cams = geometry(12, rng)
    pdata, ptruth = sim.simulate_photometry(body, albedo_truth, suns, cams, 8000, sigma_rel=0.01,
                                            seed=5)
    P, N = truth_samples(body)
    print(f"{len(cloud)} lidar points, {len(pdata)} photometric observations")

    out = {"n_lidar": len(cloud), "n_photo": len(pdata), "n_images": len(suns)}
    fits = {}
    for name, kw in (("Geometry", {}), ("Photometry", {"photometry": pdata})):
        shape = bs.BezierShape.from_cloud(cloud, n_root=6, degree=4)
        with Timer() as t:
            res = bs.fit(shape, cloud, iterations=20, **kw)
        err = truth_errors(shape, P, N)
        fits[name] = (shape, res, err)
        out[name] = {**summarize(err), "seconds": t.seconds, "iterations": len(res.history),
                     "rms_z": res.rms, "rms_photo": res.final.get("rms_photo")}
        print(f"{name}: {res.summary()}; truth RMS {out[name]['err_rms']:.3f} m, normal error "
              f"median {out[name]['ang_median']:.2f} deg, p99 {out[name]['ang_p99']:.2f} deg "
              f"({t.seconds:.0f} s)")

    # albedo map on a longitude-latitude grid of the joint model
    shape = fits["Photometry"][0]
    lon, lat, S, leaf, u, v = BP.latlon_grid(shape, 181, 91)
    a_est = shape.evaluate_albedo(leaf, u, v).reshape(S.shape[:2])
    a_tru = albedo_truth(S.reshape(-1, 3)).reshape(S.shape[:2])
    rel = 100.0 * (a_est / a_tru - 1.0)
    out["albedo_rel_err_rms_pct"] = float(np.sqrt(np.mean(rel**2)))
    out["albedo_rel_err_p99_pct"] = float(np.percentile(np.abs(rel), 99))
    print(f"albedo: RMS relative error {out['albedo_rel_err_rms_pct']:.2f} %")
    save_json("photometry", out)

    # --- figures ----------------------------------------------------------------
    lim = max(2.0, float(np.percentile(np.abs(rel), 99.5)))
    BP.latlon_row(fig_path("photometry_albedo.pdf"),
                  [(lon, lat, a_tru), (lon, lat, a_est)], ["Truth", "Joint Fit"], FULL,
                  "Geometric Albedo  [-]",
                  extra=((lon, lat, rel), "Error", "Relative Error  [%]", FIG.CMAP_DIV,
                         mpl.colors.Normalize(-lim, lim)))
    BP.histograms(fig_path("photometry_normals.pdf"),
                  {"Lidar Only": ("Geometry", fits["Geometry"][2]["angle"]),
                   "Lidar + Photometry": ("Photometry", fits["Photometry"][2]["angle"])},
                  HALF, "Normal Error  [deg]", bins=50, logx=True)


if __name__ == "__main__":
    main()
