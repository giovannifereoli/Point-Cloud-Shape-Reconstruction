"""
Open terrain: an adaptive G1 surface over the pre-TAG boulder field of Bennu.

Truth: the local terrain model in data/BENNU_preTag.obj (about 44 m x 44 m, metres;
y up in the file, rotated here to z up). The file is a closed tile: the terrain on top
of a flat base and four vertical side walls. Data: a close-range lidar scan of the
terrain only (base and side walls excluded, all facets kept as occluders) from 16
stations 60 m above the site (2 cm range noise). Boulders overhang in places, which a
single-sheet surface cannot follow: the model area that faces down is reported.

The model uses the "plane" topology (one face of quadtrees over the best-fit plane
of the cloud), residual-driven h-refinement up to level 3, and a last global fit of
the final layout.

Writes
------
results/open_terrain.json
results/figures/terrain_maps.pdf   plan view: a) shaded height, b) adaptive patch layout,
                                   c) formal normal 1-sigma, d) truth - model
"""

import os

import matplotlib as mpl
import numpy as np

from common import DATA, FULL, Timer, bs, fig_path, save_json, sim

import figstyle as FIG
from bezshape import plotting as BP

UP = np.array([0.0, 0.0, 1.0])
# the file is y up: rotate by +90 deg about x, (x, y, z) -> (x, -z, y)
ROT = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])


def terrain_faces(body):
    """Facets of the terrain surface: not the flat base, not the side walls of the tile."""
    V, F = body.V, body.F
    N = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    nz = N[:, 2] / np.linalg.norm(N, axis=1)
    base = (V[F][:, :, 2] < V[:, 2].min() + 1e-3).all(axis=1)
    lo, hi = V[:, :2].min(axis=0), V[:, :2].max(axis=0)
    C = V[F].mean(axis=1)[:, :2]
    rim = np.minimum(np.abs(C - lo), np.abs(C - hi)).min(axis=1) < 0.3  # within 0.3 m of the edge
    wall = rim & (np.abs(nz) < 0.2)
    return np.flatnonzero(~base & ~wall)


def main():
    raw = sim.TriangleMesh.load(os.path.join(DATA, "BENNU_preTag.obj"))
    V = raw.V @ ROT.T
    body = sim.TriangleMesh(V - V.mean(axis=0), raw.F, weld=False)
    centre = body.V.mean(axis=0)
    stations = centre + sim.cap_positions(16, 60.0, UP, 35.0, seed=1)
    lidar = sim.Lidar(sigma_range=0.02, sigma_angle=1e-4, max_incidence_deg=80.0)
    cloud, truth = sim.simulate_scan(body, stations, lidar, 60000, seed=2, faces=terrain_faces(body),
                                     n_occluders=600000)
    print(cloud)

    shape = bs.BezierShape.from_cloud(cloud, n_root=4, degree=3, topology="plane", up=UP)
    with Timer() as t:
        res, refined = bs.adapt(shape, cloud, threshold=2.0, max_level=3, rounds=3,
                                continuity="G1", iterations=15)
        # adapt ends with local fits: a last global pass gives one solution of the final
        # layout and its formal uncertainty everywhere
        res = bs.fit(shape, cloud, continuity="G1", iterations=15)
    pr = bs.project(shape, truth["points"])
    d = np.abs(pr.distance[pr.inside])
    levels = np.bincount(shape.keys[:, 1], minlength=4).tolist()
    out = {"n_points": len(cloud), "n_leaves": shape.n_leaves, "leaves_per_level": levels,
           "seconds": t.seconds, "rms_z": res.rms, "median_abs_z": float(np.nanmedian(np.abs(res.z))),
           "dist_rms": float(np.sqrt(np.mean(d**2))), "dist_median": float(np.median(d)),
           "dist_p99": float(np.percentile(d, 99)),
           # width of the finest patches along the two axes of the reference rectangle
           "finest_patch_m": (2.0 * shape.frame.half / (shape.n_root * 2 ** int(shape.keys[:, 1].max()))).tolist()}
    save_json("open_terrain", out)
    print(f"{shape.n_leaves} patches {levels}, {res.summary()}, distance to truth median "
          f"{out['dist_median']:.3f} m, RMS {out['dist_rms']:.3f} m ({t.seconds:.0f} s)")

    # --- figures: plan view of the model where it has data ------------------------
    # Patches beyond the footprint of the scan are only extrapolated by the
    # regularisation; faces with a vertex farther than 0.5 m from any point are masked,
    # as for any DEM.
    from scipy.spatial import cKDTree

    V, F, (fv, sv, tv) = shape.tessellate(192, return_params=True)
    near = cKDTree(cloud.points).query(V)[0] < 0.5
    F = F[near[F].all(axis=1)]
    xy, h = V[:, :2], V[:, 2]  # map coordinates (x, y) and height (z is up)
    C = V[F].mean(axis=1)  # face centroids

    # refinement level of the patch under every face (from the centroid parameters)
    leaf, _, _ = shape.locate(fv[F[:, 0]], sv[F].mean(axis=1), tv[F].mean(axis=1))
    level = shape.keys[leaf, 1]
    width0 = float(np.mean(2.0 * shape.frame.half / shape.n_root))  # root patch width [m]

    # formal normal 1-sigma at the face centroids
    pc = bs.project(shape, C)
    sig = bs.normal_sigma(shape, res, pc.leaf, pc.u, pc.v)
    # signed distance truth - model of dense truth samples, averaged per face
    P, _, _ = body.sample(400000, np.random.default_rng(4), faces=terrain_faces(body))
    pt = bs.project(shape, P)
    ok = pt.inside
    err = BP.points_to_faces(V, F, pt.S[ok], pt.distance[ok])
    out.update(sigma_median=float(np.median(sig)), sigma_p95=float(np.percentile(sig, 95)),
               err_face_rms=float(np.sqrt(np.mean(err**2))), root_patch_m=width0)
    save_json("open_terrain", out)

    # model area facing down (folds over overhangs)
    Nf = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    area = np.linalg.norm(Nf, axis=1)
    out["folded_area_fraction"] = float(area[Nf[:, 2] < 0].sum() / area.sum())
    save_json("open_terrain", out)

    lim = 0.3
    hf = h[F].mean(axis=1)
    n_lev = int(shape.keys[:, 1].max()) + 1
    panels = [
        dict(value=hf, shade=BP.hillshade(V, F), cmap=FIG.CMAP_SEQ,
             norm=mpl.colors.Normalize(*np.percentile(hf, [1, 99]), clip=True),
             title="a) Model height (hillshade)", label="Height  [m]"),
        dict(value=level, cmap=mpl.colormaps["cividis"].resampled(n_lev),
             norm=mpl.colors.BoundaryNorm(np.arange(n_lev + 1) - 0.5, n_lev),
             ticks=np.arange(n_lev), ticklabels=[f"{width0 / 2**k:.3g}" for k in range(n_lev)],
             title="b) Adaptive patch layout", label="Patch width  [m]"),
        dict(value=1e3 * sig, cmap=FIG.CMAP_SEQ,
             norm=mpl.colors.Normalize(*np.percentile(1e3 * sig, [1, 99]), clip=True),
             title="c) Formal normal $1\\sigma$", label="$\\sigma_n$  [mm]"),
        dict(value=err, cmap=FIG.CMAP_DIV, norm=mpl.colors.Normalize(-lim, lim, clip=True),
             title="d) Truth $-$ model", label="Signed distance  [m]"),
    ]
    BP.plan_maps(fig_path("terrain_maps.pdf"), xy, F, panels, FULL)


if __name__ == "__main__":
    main()
