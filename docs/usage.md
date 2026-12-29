# Usage

All entry points are in the `bezshape` package; figures in `bezshape.plotting`
(needs matplotlib and the repository's `figstyle.py`).

## Point clouds

```python
import numpy as np
import bezshape as bs

cloud = bs.PointCloud(X, cov=C)            # X (N, 3); C (N, 3, 3) full covariances
cloud = bs.PointCloud(X, sigma=0.5)        # isotropic 1-sigma for every point
cloud = bs.PointCloud(X, cov=s2)           # (N,) variances, (N, 3) diagonals or (3, 3) common
cloud = bs.PointCloud.from_file("data/Itokawa_pc.mat", sigma=1.0, scale=1000.0)  # .obj .mat .npy .npz .txt
both = cloud_a + cloud_b                   # concatenation
```

## A model

```python
shape = bs.BezierShape.from_cloud(cloud, n_root=8, degree=4)             # closed body
shape = bs.BezierShape.from_cloud(cloud, n_root=4, degree=3,
                                  topology="plane", up=[0, 0, 1])         # open terrain
```

`n_root` root patches per cube-face side (6 n_root² patches) and the degree `p` set the
starting resolution (h and p).

## Global fit

```python
res = bs.fit(shape, cloud, continuity="G1")       # or "C0" (default)
print(res.summary())
res.rms          # normalized RMS residual (about 1 when the model fits to the noise)
res.z            # normalized normal residual of every point
res.leaf_rms     # normalized residual RMS per patch
```

Options (keywords of `fit` or a `bs.FitOptions`):

| Option | Default | Meaning |
|---|---|---|
| `continuity` | `"C0"` | `"C0"` positions, `"G1"` also tangent planes |
| `smoothing` | 0.01 | thin-plate cut-off length, face units (a cube face is 1 wide) |
| `smoothing_start` | 0.1 | continuation: start value, halved each iteration |
| `crease` | 1.0 | C0 only: bending penalty across patch edges (0: free creases) |
| `ridge` | 1e-5 | pull towards the reference shape, relative to the data |
| `damping` | 0.05 | point-to-point fraction of the weights |
| `iterations`, `tol` | 12, 1e-3 | outer iterations; stop on relative change of the RMS |
| `robust`, `robust_k` | None, 3 | `"huber"` or `"cauchy"` reweighting of outliers |
| `init` | `"auto"` | `"radial"` (from the reference ellipsoid) or `"project"` |
| `verbose` | False | print every iteration |

`callback=f` calls `f(record, shape)` after every iteration (e.g. to save the control
points for a movie, see `examples/08_movie.py`).

Every record of `res.history` holds the normalized and metric residual RMS, the number
of points used, the G1 violation and multiplier iterations, the wall time of the
iteration split into `t_assemble`, `t_solve` (factorization and constrained solve) and
`t_project`, the number of `unknowns` and the stored nonzeros of the sparse factor
(`factor_nnz`, about 12 bytes each).

The points are projected in chunks of 8192 and assembled patch by patch, so the
working memory of a fit is the data, the sparse normal matrix and its factor, plus a
fixed amount: it does not grow with the size of the cloud. `examples/09_resources.py`
measures single-core time and memory against the problem size.

## hp-refinement

```python
new = shape.refine(leaves)                 # split: exact, the surface does not change
new = shape.elevate(leaves, by=1)          # raise the degree: exact
res, refined = bs.adapt(shape, cloud, threshold=1.5, max_level=3)   # residual-driven
```

`leaves` are indices, a boolean mask, or keys `(face, level, i, j)`.
`shape.leaves_near(points, ring=1)` gives the patches under some points plus a ring of
neighbours.

## Local update

```python
shape.refine(shape.leaves_near(new_cloud, ring=0))       # finer patches under the new data
region = shape.leaves_near(new_cloud, ring=1)
res = bs.fit(shape, old_cloud + new_cloud, continuity="G1", region=region)
```

Only the patches in `region` change; the rest of the model is bit-for-bit the same and
the continuity across the region border is exact. Only the points that project on the
region or on one ring of patches around it are followed, so the cost scales with the
region, not with the body or the cloud.

## Diagnostics and uncertainty

```python
d = bs.continuity_defects(shape)           # 'gap' [length], 'angle' [deg] across patches
stats = bs.residual_stats(shape, cloud)    # residuals of any cloud against the model
pr = bs.project(shape, points)             # foot points, normals, signed distances
sig = bs.normal_sigma(shape, res, pr.leaf, pr.u, pr.v)   # formal normal 1-sigma
mp = shape.mass_properties()               # area, volume, centroid, inertia
```

## Photometry

```python
data = bs.PhotometricData(points, sun, observer, reflectance, sigma, bs.LunarLambert())
res = bs.fit(shape, cloud, photometry=data)          # geometry, then geometry + albedo
albedo = shape.evaluate_albedo(leaf, u, v)
```

## Gravity and slopes

```python
from bezshape.gravity import surface_slopes
out = surface_slopes(shape, density=1900.0, period_hours=12.13, m=40)
out["slope"], out["acc"], out["mass"]
```

## Saving

```python
shape.save("model.npz"); shape = bs.BezierShape.load("model.npz")
shape.export_obj("model.obj")              # watertight triangle mesh
V, F = shape.tessellate(64)
```

## Simulation

```python
from bezshape import simulate as sim
body = sim.TriangleMesh.load("data/Itokawa.obj", scale=1000.0).centered()   # or sim.lumpy_body()
cloud, truth = sim.simulate_scan(body, sim.sphere_positions(40, 2500.0),
                                 sim.Lidar(sigma_range=0.5, sigma_angle=1e-4), 60000)
local, _ = sim.simulate_scan(body, sim.cap_positions(12, 600.0, site, 8.0),
                             sim.Lidar(0.05, 5e-5), 30000, faces=body.faces_in_cap(site, 10.0))
data, ptruth = sim.simulate_photometry(body, albedo_fn, suns, cameras, n_per_image=8000)
```

## Figures

```python
from bezshape import plotting as BP
BP.shape_scene("model.pdf", shape, width=3.2)                       # 3-D, patch layout
BP.shape_scene("sigma.pdf", shape, 3.2, field=values, mesh=(V, F))   # any per-face field
BP.profile(...)          # a section with formal error bands against a truth
BP.fit_movie("fit.mp4", shape, snapshots, res.history, field_fn, norm, label)
BP.plan_maps("maps.pdf", xy, F, panels, width)   # top-down maps of an open terrain
BP.hillshade(V, F)       # map hillshade factor per face
```
