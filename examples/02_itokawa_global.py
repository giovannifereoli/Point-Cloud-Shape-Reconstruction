"""
Global fit of Itokawa from a simulated lidar survey: C0 against G1 stitching.

Truth: the Itokawa shape model (49 152 facets) in metres. Data: 60 000 lidar returns
from 40 stations at 2.5 km, each with its own anisotropic covariance (range noise
0.5 m, pointing noise 0.1 mrad). Model: 8 x 8 root patches per cube face (384
bi-quartic patches).

Writes
------
results/itokawa_global.json            metrics of both fits
results/cache/itokawa_{C0,G1}.npz      fitted models (used by later examples)
results/cache/itokawa_{C0,G1}_iterations.npz  control points at every iteration (movie)
results/figures/itokawa_model.pdf      G1 model with its patch layout
results/figures/itokawa_convergence.pdf
results/figures/itokawa_continuity.pdf normal-angle jumps across patch boundaries
results/figures/itokawa_error.pdf      signed distance truth - model on the G1 model
results/figures/itokawa_sigma.pdf      formal normal 1-sigma of the G1 model
results/figures/itokawa_profile.pdf    equatorial section with formal error bands
"""

import os

import matplotlib as mpl
import numpy as np

from common import (CACHE, FULL, HALF, ITOKAWA, Timer, bs, fig_path, itokawa, itokawa_survey,
                    save_json, summarize, truth_errors, truth_samples)

import figstyle as FIG
from bezshape import plotting as BP

N_ROOT, DEGREE = 8, 4


def main():
    body = itokawa()
    cloud, truth = itokawa_survey(body)
    P, N = truth_samples(body)
    print(f"Itokawa: {len(cloud)} points, volume {body.volume:.4g} m^3")

    out = {"setup": {**ITOKAWA, "n_root": N_ROOT, "degree": DEGREE,
                     "sigma_iso_median": float(np.median(cloud.sigma_iso))}}
    results = {}
    for cont in ("C0", "G1"):
        shape = bs.BezierShape.from_cloud(cloud, n_root=N_ROOT, degree=DEGREE)
        snaps = [shape.get_cp()]  # the reference ellipsoid, then every iteration
        with Timer() as t:
            res = bs.fit(shape, cloud, continuity=cont, iterations=25, verbose=True,
                         callback=lambda rec, s: snaps.append(s.get_cp()))
        np.savez_compressed(os.path.join(CACHE, f"itokawa_{cont}_iterations.npz"),
                            cp=np.array(snaps), rms=[h["rms_z"] for h in res.history])
        err = truth_errors(shape, P, N)
        # formal (noise-only) normal 1-sigma at the foot points of the truth samples
        pr = bs.project(shape, P)
        sig = bs.normal_sigma(shape, res, pr.leaf, pr.u, pr.v)
        ratio = np.abs(pr.distance) / sig
        mp = shape.mass_properties()
        dfx = bs.continuity_defects(shape, n=11)
        results[cont] = (shape, res, dfx, pr, sig)
        shape.save(os.path.join(CACHE, f"itokawa_{cont}.npz"))
        out[cont] = {
            **summarize(err),
            "seconds": t.seconds,
            "iterations": len(res.history),
            "kept": res.selected,
            "rms_z": res.rms,
            "history": [h["rms_z"] for h in res.history],
            "seconds_per_iteration": float(np.mean([h["seconds"] for h in res.history])),
            "g1_violation": res.final["g1_violation"],
            "al_iterations": res.final["al_iterations"],
            "n_leaves": shape.n_leaves,
            "n_cp": shape.n_cp,
            "n_master": shape.c0_basis().n_master,
            "volume_rel_err": float(mp["volume"] / body.volume - 1.0),
            "gap_max": float(dfx["gap"].max()),
            "angle_median": float(np.median(dfx["angle"])),
            "angle_p99": float(np.percentile(dfx["angle"], 99)),
            "angle_max": float(dfx["angle"].max()),
            "sigma_n_median": float(np.median(sig)),
            "sigma_n_p99": float(np.percentile(sig, 99)),
            "err_over_sigma_rms": float(np.sqrt(np.mean(ratio**2))),
            "within_1_2_3_sigma": [float(np.mean(ratio <= k)) for k in (1, 2, 3)],
        }
        print(f"{cont}: {res.summary()}; truth RMS {out[cont]['err_rms']:.3f} m, "
              f"{t.seconds:.1f} s, max normal jump {out[cont]['angle_max']:.3g} deg")
    out["patch_size_m"] = float(np.sqrt(body.area / results["G1"][0].n_leaves))  # sqrt(mean area)

    # ablation: C0 without the edge-bending term (FitOptions.crease = 0) folds along
    # poorly observed patch edges
    shape = bs.BezierShape.from_cloud(cloud, n_root=N_ROOT, degree=DEGREE)
    res = bs.fit(shape, cloud, continuity="C0", crease=0.0, iterations=25)
    dfx = bs.continuity_defects(shape, n=11)
    out["C0_no_edge_term"] = {**summarize(truth_errors(shape, P, N)), "rms_z": res.rms,
                              "iterations": len(res.history),
                              "angle_median": float(np.median(dfx["angle"])),
                              "angle_max": float(dfx["angle"].max())}
    print(f"C0 without edge term: truth RMS {out['C0_no_edge_term']['err_rms']:.3f} m, max "
          f"{out['C0_no_edge_term']['err_max']:.2f} m, max normal jump {dfx['angle'].max():.1f} deg")
    save_json("itokawa_global", out)

    # --- figures ----------------------------------------------------------------
    shape_g1, res_g1, _, pr, sig = results["G1"]
    BP.shape_scene(fig_path("itokawa_model.pdf"), shape_g1, HALF)
    V, F = shape_g1.tessellate(64)
    d_face = BP.points_to_faces(V, F, pr.S, pr.distance)
    BP.shape_scene(fig_path("itokawa_error.pdf"), shape_g1, HALF, field=d_face, mesh=(V, F),
                   cmap=FIG.CMAP_DIV, norm=mpl.colors.Normalize(-1.5, 1.5),
                   label="Truth $-$ Model  [m]", outlines=False)
    s_face = BP.points_to_faces(V, F, pr.S, sig)
    BP.shape_scene(fig_path("itokawa_sigma.pdf"), shape_g1, HALF, field=s_face, mesh=(V, F),
                   cmap=FIG.CMAP_SEQ, norm=mpl.colors.LogNorm(s_face.min(), s_face.max()),
                   label=r"Formal Normal 1$\sigma$  [m]", outlines=False)

    # equatorial section (z = 0) with the formal error bands of the model
    Pd, _, _ = body.sample(600000, np.random.default_rng(9))
    Pd = Pd[np.abs(Pd[:, 2]) < 0.4]
    prd = bs.project(shape_g1, Pd)
    sgd = bs.normal_sigma(shape_g1, res_g1, prd.leaf, prd.u, prd.v)
    frac = BP.profile(fig_path("itokawa_profile.pdf"), FULL, BP.mesh_section(body.V, body.F),
                      BP.mesh_section(V, F), cloud.points[np.abs(cloud.points[:, 2]) < 1.0],
                      np.degrees(np.arctan2(Pd[:, 1], Pd[:, 0])), prd.distance, sgd)
    out["profile_within_1_2_3_sigma"] = frac
    save_json("itokawa_global", out)
    BP.convergence(fig_path("itokawa_convergence.pdf"),
                   {"C$^0$": ("C0", out["C0"]["history"]), "G$^1$": ("G1", out["G1"]["history"])},
                   HALF)
    BP.histograms(fig_path("itokawa_continuity.pdf"),
                  {"C$^0$": ("C0", results["C0"][2]["angle"]),
                   "G$^1$": ("G1", results["G1"][2]["angle"])},
                  HALF, "Normal Jump Across Patch Boundaries  [deg]", bins=60, logx=True)


if __name__ == "__main__":
    main()
