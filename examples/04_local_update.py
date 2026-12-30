"""
Local update of a global model with a close-range campaign over one site.

1. Global G1 fit of the Itokawa survey (as in 02_itokawa_global.py).
2. A close-range lidar campaign over a 10 deg cap (12 stations at 600 m, 5 cm range
   noise) adds dense points over the site only.
3. The leaves under the new points are split twice (exact subdivision, shape
   unchanged), and only those leaves plus one ring of neighbours are re-fitted, with
   the old and new points; the rest of the model is held fixed. G1 continuity across
   the region border is part of the local problem.

Checks: the model outside the region is bit-for-bit unchanged, the patch boundaries
stay G1 everywhere, and the local fit matches a global re-fit of the refined model in
the site at a fraction of its cost.

Writes
------
results/local_update.json
results/figures/local_scene.pdf    normal 1-sigma after the update, region outlined
results/figures/local_error.pdf    distance to the truth in the site, before / after
results/figures/local_sigma.pdf    normal 1-sigma in the site, before / after
"""

import matplotlib as mpl
import numpy as np

from common import (HALF, Timer, bs, fig_path, itokawa, itokawa_survey, save_json, sim,
                    summarize, truth_errors)

import figstyle as FIG
from bezshape import plotting as BP

SITE = np.array([0.35, -0.45, 0.82]) / np.linalg.norm([0.35, -0.45, 0.82])
CAP_DEG = 10.0  # half angle of the site, seen from the centre of mass
CAMPAIGN = dict(n_obs=12, range_m=600.0, sigma_range=0.05, sigma_angle=5e-5, n_points=30000)
N_SPLIT = 2  # refinement levels added under the new data


def main():
    body = itokawa()
    cloud, _ = itokawa_survey(body)

    # --- 1. global model --------------------------------------------------------
    shape = bs.BezierShape.from_cloud(cloud, n_root=8, degree=4)
    with Timer() as t_glob:
        res_g = bs.fit(shape, cloud, continuity="G1", iterations=25)
    print(f"global: {res_g.summary()} ({t_glob.seconds:.1f} s)")
    before = shape.copy()

    # --- 2. close-range campaign over the site ---------------------------------
    faces = body.faces_in_cap(SITE, CAP_DEG)
    stations = sim.cap_positions(CAMPAIGN["n_obs"], CAMPAIGN["range_m"], SITE, 0.8 * CAP_DEG, seed=3)
    lidar = sim.Lidar(sigma_range=CAMPAIGN["sigma_range"], sigma_angle=CAMPAIGN["sigma_angle"])
    local, _ = sim.simulate_scan(body, stations, lidar, CAMPAIGN["n_points"], seed=2, faces=faces)
    Ps, Ns, _ = body.sample(20000, np.random.default_rng(7), faces=faces)  # truth in the site
    print(f"campaign: {len(local)} points, median sigma {np.median(local.sigma_iso):.3f} m")

    # --- 3. refine under the new data, fit locally -----------------------------
    for _ in range(N_SPLIT):
        shape.refine(shape.leaves_near(local, ring=0))
    region = shape.leaves_near(local, ring=1)
    data = cloud + local
    refined = shape.copy()  # refined, not yet re-fitted (start of the global comparison)
    with Timer() as t_loc:
        res_l = bs.fit(shape, data, continuity="G1", region=region, iterations=25)
    n_free = int(shape.c0_basis().free_masters(np.isin(np.arange(shape.n_leaves), region)).sum())
    print(f"local: {res_l.summary()} ({t_loc.seconds:.1f} s, {len(region)} leaves, "
          f"{3 * n_free} unknowns)")

    # the model outside the region is unchanged: compare on a dense parameter grid
    _, _, (fc, s, t) = before.tessellate(96, return_params=True)
    leaf, _, _ = shape.locate(fc, s, t)
    out = ~np.isin(leaf, region)
    change_out = float(np.max(np.abs(shape.evaluate_params(fc[out], s[out], t[out])["S"]
                                     - before.evaluate_params(fc[out], s[out], t[out])["S"])))
    dfx = bs.continuity_defects(shape, n=11)
    print(f"max change outside the region: {change_out:.3g} m; max normal jump "
          f"{dfx['angle'].max():.3g} deg; max gap {dfx['gap'].max():.3g} m")

    # global re-fit of the refined model, for comparison
    with Timer() as t_ref:
        bs.fit(refined, data, continuity="G1", iterations=25)

    # --- accuracy and formal uncertainty in the site ---------------------------
    e_before = truth_errors(before, Ps, Ns)
    e_local = truth_errors(shape, Ps, Ns)
    e_global = truth_errors(refined, Ps, Ns)
    pb, pl = bs.project(before, Ps), bs.project(shape, Ps)
    sig_before = bs.normal_sigma(before, res_g, pb.leaf, pb.u, pb.v)
    sig_after = bs.normal_sigma(shape, res_l, pl.leaf, pl.u, pl.v)

    out_json = {
        "campaign": {**CAMPAIGN, "cap_deg": CAP_DEG, "site": SITE.tolist(), "n_local": len(local)},
        "global_seconds": t_glob.seconds,
        "local_seconds": t_loc.seconds,
        "refined_global_seconds": t_ref.seconds,
        "region_leaves": int(len(region)),
        "total_leaves": int(shape.n_leaves),
        "local_unknowns": 3 * n_free,
        "global_unknowns": 3 * int(shape.c0_basis().n_master),
        "max_change_outside": change_out,
        "max_normal_jump_deg": float(dfx["angle"].max()),
        "max_gap": float(dfx["gap"].max()),
        "site_before": summarize(e_before),
        "site_local": summarize(e_local),
        "site_global_refit": summarize(e_global),
        "sigma_n_before_median": float(np.median(sig_before)),
        "sigma_n_after_median": float(np.median(sig_after)),
        "local_rms_z": res_l.rms,
    }
    save_json("local_update", out_json)
    for k in ("site_before", "site_local", "site_global_refit"):
        print(f"{k}: RMS {out_json[k]['err_rms']:.3f} m, p99 {out_json[k]['err_p99']:.3f} m")

    # --- figures ----------------------------------------------------------------
    BP.histograms(fig_path("local_error.pdf"),
                  {"Global Model": ("G1", e_before["dist"]), "Local Update": ("Local", e_local["dist"])},
                  HALF, "Distance to Truth in the Site  [m]", bins=50, logx=True)
    BP.histograms(fig_path("local_sigma.pdf"),
                  {"Global Model": ("G1", sig_before), "Local Update": ("Local", sig_after)},
                  HALF, r"Normal 1$\sigma$ in the Site  [m]", bins=50, logx=True)

    # normal 1-sigma over the whole body after the update (outside: the global model)
    V, F, (fc, s, t) = shape.tessellate(72, return_params=True)
    leaf, u, v = shape.locate(fc, s, t)
    inside = np.isin(leaf, region)
    sig = np.empty(len(V))
    sig[inside] = bs.normal_sigma(shape, res_l, leaf[inside], u[inside], v[inside])
    lb, ub, vb = before.locate(fc[~inside], s[~inside], t[~inside])
    sig[~inside] = bs.normal_sigma(before, res_g, lb, ub, vb)
    face_sig = np.exp(np.mean(np.log(np.maximum(sig[F], 1e-6)), axis=1))
    elev = float(np.degrees(np.arcsin(SITE[2]))) - 10.0
    azim = float(np.degrees(np.arctan2(SITE[1], SITE[0])))
    BP.shape_scene(fig_path("local_scene.pdf"), shape, HALF, field=face_sig, mesh=(V, F),
                   cmap=FIG.CMAP_SEQ, norm=mpl.colors.LogNorm(face_sig.min(), face_sig.max()),
                   label=r"Normal 1$\sigma$  [m]", highlight=region, highlight_color=FIG.GREEN,
                   view=(elev, azim))


if __name__ == "__main__":
    main()
