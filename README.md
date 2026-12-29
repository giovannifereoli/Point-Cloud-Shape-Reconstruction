# bezshape: small-body shape models from point clouds with Bézier patches

`bezshape` estimates the shape of an asteroid or comet, or of a terrain on its surface,
from a point cloud in which **every point has its own 3×3 covariance** (lidar returns,
stereo points, landmarks). The surface is a set of tensor-product Bézier patches on a
quadtree forest over the six faces of a cube (one face for an open terrain), with:

* **hp-refinement**: the number of patches (split any patch in four) and their
  polynomial degree (raise it), both exact and local;
* **C0 or G1 stitching**: exact continuity of position by elimination, or of the
  tangent plane by linear constraints (normal jumps of 1e-7 degrees);
* **global or local fits**: refit only the zone that received new data; the rest of
  the model does not change and the continuity across the border is exact;
* **formal uncertainty** of the surface along its normal from the normal equations;
* optional **photometry** (Lambert, Lommel–Seeliger, lunar-Lambert; albedo map),
  **polyhedron gravity**, and **slopes**;
* a **simulation pipeline** for point clouds and images of a known truth.

![Global G1 fit of Itokawa, iteration by iteration](results/movies/itokawa_fit_G1.gif)

*The fit of Itokawa from a simulated lidar survey, iteration by iteration: color is the
signed distance truth − model, lines are the patch boundaries; right, the normalized
residual RMS.*

## Install

```bash
pip install -e ".[plot,test]"     # numpy, scipy; matplotlib for figures; pytest
pip install scikit-sparse          # optional: CHOLMOD, faster factorizations
```

Python ≥ 3.10. Figures follow the style of `figstyle.py` (CMU Serif if available).

## Quick start

```python
import bezshape as bs

cloud = bs.PointCloud(points, cov)                     # (N, 3) and (N, 3, 3)
shape = bs.BezierShape.from_cloud(cloud, n_root=8, degree=4)   # 6 x 8 x 8 patches
res = bs.fit(shape, cloud, continuity="G1")
print(res.summary())                                   # normalized RMS ~ 1 at the noise

# local update with new data over a site
shape.refine(shape.leaves_near(new, ring=0))           # finer patches under the new data
res = bs.fit(shape, cloud + new, continuity="G1", region=shape.leaves_near(new, ring=1))

pr = bs.project(shape, X)                              # foot points of any points X
sig = bs.normal_sigma(shape, res, pr.leaf, pr.u, pr.v) # formal 1-sigma along the normal
```

See [`docs/usage.md`](docs/usage.md) for the API and [`docs/method.md`](docs/method.md)
for the equations.

## Examples and results

`python examples/run_all.py` rebuilds everything in `results/` (figures in
`results/figures`, metrics in `results/*.json`, the movie in `results/movies`).

| Script | What it shows | Main outputs |
| --- | --- | --- |
| `01_quickstart.py` | analytic lumpy body, adaptive h-refinement | `quickstart_scene.pdf` |
| `02_itokawa_global.py` | global C0 vs G1 fit of Itokawa, formal vs actual error | `itokawa_*.pdf` |
| `03_hp_study.py` | accuracy and time against patches and degree | `itokawa_hp.pdf`, `itokawa_time.pdf` |
| `04_local_update.py` | local refinement and refit under a close-range campaign | `local_*.pdf` |
| `05_photometry.py` | joint lidar + image fit: normals and albedo | `photometry_*.pdf` |
| `06_slopes.py` | polyhedron gravity and slopes of the G1 model | `itokawa_slope*.pdf` |
| `07_open_terrain.py` | adaptive open surface over a Bennu boulder field | `terrain_maps.pdf` |
| `08_movie.py` | the movie above | `results/movies/` |
| `09_resources.py` | single-core time and memory against problem size | `resources.pdf`, `resources.png` |

Main numbers (simulated data, Apple M3 Pro laptop; `results/*.json` has the rest):

| Case | Setup | Result |
| --- | --- | --- |
| Itokawa, global G1 | 60,000 points, 384 patches of degree 4, 18,438 unknowns | distance to the truth 0.29 m RMS, 2.8 m max; normal jumps below 1e-7 deg; 54 s |
| Itokawa, global C0 | same | 0.28 m RMS, 2.7 m max; normal jumps up to 42 deg; 56 s |
| hp study | 2 to 12 patches per cube edge, degree 3 to 5 | 1.1 to 1.6 m down to 0.22 m RMS at 64,806 unknowns |
| Local update | 42 of 420 patches refit after a close-range campaign | site error 0.38 m to 0.038 m; rest of the model moves by 6e-14 m; 7 s against 34 s for a global refit |
| Photometry | 6,000 lidar points plus 31,947 image samples | distance error 1.34 m to 0.78 m; median normal error 13.5 deg to 4.2 deg; albedo error 2.5 % RMS |
| Slopes | polyhedron gravity of the G1 model | mean slope 13.07 deg against 13.31 deg; slope error 3.0 deg RMS |
| Bennu terrain | 56,249 points, adaptive open surface (616 patches, 1.9 to 15.3 m) | distance to the truth 0.07 m median, 0.15 m RMS |

## Can it run on board?

Short answer: the method fits the memory and time of a flight computer; this code
does not, because it is a Python and SciPy prototype, not flight software.
`examples/09_resources.py` measures one core (BLAS threads off) against the size of the
problem; the result is `results/figures/resources.pdf`:

![Single-core time and memory against the number of unknowns](results/figures/resources.png)

| Case | Unknowns | Time per iteration | Total | Factor | Working memory |
| --- | ---: | ---: | ---: | ---: | ---: |
| Global, 24 patches | 1,158 | 0.48 s | 12 s | 6 MB | 61 MB |
| Global, 384 patches | 18,438 | 2.1 s | 30 s | 155 MB | 492 MB |
| Global, 864 patches | 41,478 | 4.4 s | 44 s | 364 MB | 1,096 MB |
| Local update, site + 1 ring | 1,803 | 0.29 s | 5 s | 5 MB | 67 MB |
| Local update, site + 3 rings | 3,255 | 0.34 s | 5.5 s | 10 MB | 94 MB |

*Working memory* is every array the fit allocates (traced with `tracemalloc`) plus the
sparse factor; the Python interpreter and its libraries add about 95 MB on top.

What this means:

* **CPU.** The cost per iteration is the projection of the points (linear in the
  points, 0.35 s for 60,000) plus one sparse factorization (grows faster than linear and
  dominates above about 10,000 unknowns). A local update stays small whatever the size
  of the whole model, because only the patches under the new data are unknowns.
* **Memory.** The points are streamed in blocks of 8,192, so memory is set by the
  number of unknowns, not of points. A local update needs under 100 MB; a global
  model with 18,000 unknowns about 0.5 GB, two thirds of it in the sparse assembly.
* **Flight computers.** A RAD750 3U board has 128 MB of memory and a 110 to 200 MHz
  processor ([BAE datasheet][rad750], [3U board listing][rad750-3u]); the Snapdragon 801
  of the Ingenuity helicopter has 2 GB and a 2.26 GHz quad core
  ([report][ingenuity]). The working memory of a local update (under 100 MB) is below
  the 128 MB of the RAD750 board, though tight once the flight software shares it;
  global models up to about 18,000 unknowns fit within 2 GB. A RAD750 is roughly two orders of magnitude
  slower than one laptop core (a rough estimate, not a measurement), so on board a
  local update would take minutes rather than seconds, which is still short against
  the hours to days between survey campaigns. Newer processors such as the
  [PIC64-HPSC][hpsc] narrow the gap.
* **What a flight version needs.** A C or C++ implementation with a sparse Cholesky
  factorization and a nested-dissection ordering, preallocated memory, and the
  assembly written directly into the pattern of the factor, which removes most of the
  assembly memory. For comparison, the natural-feature tracking of OSIRIS-REx ran on
  its baseline flight computer and processed 3 to 4 images in the final seconds of the
  descent ([NASA GNC presentation][obdp]).

[rad750]: https://www.baesystems.com/en-us/dam/jcr:c297f318-c618-4015-9399-adf76ac5cf55/16-f78-RAD750-Component-datasheet-2025-web.2025-06-25-21-57-42.pdf
[rad750-3u]: https://satsearch.co/products/bae-systems-rad750-3u-compact-pci-single-board-computer
[ingenuity]: https://9to5google.com/2021/04/19/nasa-ingenuity-qualcomm-snapdragon/
[hpsc]: https://www.microchip.com/en-us/products/microprocessors/64-bit-mpus/pic64-hpsc
[obdp]: https://indico.esa.int/event/225/contributions/4249/attachments/3355/4393/OBDP2019-S01-01-NASA_Dennehy_A_NASA_GNC_Viewpoint_on_On-Board_Processing.pdf

## Repository

```text
bezshape/      the package (shape, topology, continuity, fitting, solvers, projection,
               photometry, gravity, simulate, plotting)
examples/      scripts that produce every result
tests/         pytest suite (python -m pytest)
docs/          method and usage
paper/         JGCD Engineering Note (LaTeX)
data/          truth shape models (Itokawa, Eros, Bennu site) and legacy point clouds
results/       figures, metrics, movies (results/cache is git-ignored)
figstyle.py    figure style
```

## Data

`data/Itokawa.obj` (49,152 facets) is used as the Itokawa truth; its plate count
matches the 64q version of the Gaskell Itokawa shape model (PDS data set
HAY-A-AMICA-5-ITOKAWASHAPE-V1.0). `data/BENNU_preTag.obj` is a pre-TAG terrain model of
a Bennu site, `data/Eros.obj` a shape model of Eros. TODO: confirm the provenance and
terms of use of each file before distributing them.

## License

MIT, see [`LICENSE`](LICENSE).
