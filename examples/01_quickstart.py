"""
Quick start: simulate a lidar scan of an analytic body and fit a Bézier shape to it.

Runs in about half a minute and needs no data files. Shows the whole workflow:

1. a truth body and a simulated point cloud with per-point covariances;
2. a global fit (C0 or G1 stitching, h = root patches per cube face side, p = degree);
3. diagnostics: normalised residuals, continuity across patches, distance to the truth;
4. hp-refinement where the residuals are large, re-fitted locally;
5. saving the model and a mesh.

Writes
------
results/quickstart.json
results/cache/quickstart.npz, results/cache/quickstart.obj
results/figures/quickstart_scene.pdf
"""

import os

import numpy as np

from common import CACHE, HALF, bs, fig_path, save_json, sim

from bezshape import plotting as BP


def main():
    # 1. truth: an ellipsoid with hills and craters (~1 km); 40 lidar stations at 3 km
    body = sim.lumpy_body(axes=(500.0, 360.0, 280.0), n_features=40, amplitude=0.06, seed=3)
    lidar = sim.Lidar(sigma_range=0.5, sigma_angle=2e-4)  # 0.5 m range, 0.2 mrad pointing
    cloud, truth = sim.simulate_scan(body, sim.sphere_positions(40, 3000.0), lidar, 30000, seed=1)
    print(cloud)

    # 2. model: 2 x 2 root patches per cube face, bicubic (deliberately coarse); global G1 fit
    shape = bs.BezierShape.from_cloud(cloud, n_root=2, degree=3)
    res = bs.fit(shape, cloud, continuity="G1", verbose=True)
    print(shape)
    print(res.summary())

    # 3. diagnostics
    P, N, _ = body.sample(20000, np.random.default_rng(0))
    dist = np.abs(bs.project(shape, P).distance)
    jumps = bs.continuity_defects(shape)
    print(f"distance to truth: RMS {np.sqrt(np.mean(dist**2)):.3f} m, max {dist.max():.3f} m; "
          f"max gap {jumps['gap'].max():.2e} m, max normal jump {jumps['angle'].max():.2e} deg")

    # 4. split the patches whose normalised residual RMS exceeds 1.3, refit locally
    res2, refined = bs.adapt(shape, cloud, threshold=1.3, max_level=2, rounds=3, continuity="G1")
    dist2 = np.abs(bs.project(shape, P).distance)
    print(f"after adaptivity: {shape.n_leaves} patches ({len(refined)} new), distance RMS "
          f"{np.sqrt(np.mean(dist2**2)):.3f} m")

    # 5. save
    shape.save(os.path.join(CACHE, "quickstart.npz"))
    shape.export_obj(os.path.join(CACHE, "quickstart.obj"))
    mp = shape.mass_properties()
    save_json("quickstart", {
        "n_points": len(cloud), "n_leaves": shape.n_leaves, "rms_z": res2.rms,
        "dist_rms": float(np.sqrt(np.mean(dist2**2))), "volume_model": mp["volume"],
        "volume_truth": body.volume, "max_normal_jump_deg": float(bs.continuity_defects(shape)["angle"].max()),
    })
    BP.shape_scene(fig_path("quickstart_scene.pdf"), shape, HALF, highlight=refined,
                   highlight_color=BP.CASE_COLOR["Local"],
                   handles=[BP.outline_handle(), BP.outline_handle(BP.CASE_COLOR["Local"], 0.9)],
                   labels=["Patch Boundaries", "Refined Patches"])


if __name__ == "__main__":
    main()
