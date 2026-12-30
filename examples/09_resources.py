"""
Computational resources: single-core time and memory of global and local fits.

Can the estimator run on a flight computer? Every case runs in a fresh process with
one thread (BLAS and OpenMP limited to one), so its wall time is single-core time
and its peak resident memory is its own:

* global G1 fits of Itokawa (the survey of 02_itokawa_global.py, 60 000 points,
  degree 4) with n_root in {2, 4, 6, 8, 12} root patches per cube-face side;
* local G1 updates of the 8 x 8 model of 02 under the close-range campaign of
  04_local_update.py (refined twice under the new data), with the region grown by
  0 to 3 rings of neighbours.

Per case: unknowns, iterations, wall time per iteration split into assembly
(weights, point blocks, regularisation, reduction to the masters), factorisation
plus constrained solve, and projection of the points; memory of the data; and the
working memory of the fit, measured two ways:

* arrays + factor: peak of the numpy arrays the fit allocates (traced with
  tracemalloc in a second, untimed pass) plus the sparse factor (12 bytes per stored
  nonzero), i.e. what an implementation of the algorithm needs;
* Python process: peak resident memory above the baseline of the process
  (interpreter, libraries and data loaded), which adds the allocator overhead of
  this prototype.

Writes
------
results/resources.json
results/figures/resources.pdf   a) single-core time per iteration, b) memory
results/figures/resources.png   the same figure, shown in the README
"""

import json
import os
import subprocess
import sys
import tracemalloc

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SINGLE_THREAD = {k: "1" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                                  "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")}
GLOBAL_N_ROOT = (2, 4, 6, 8, 12)
LOCAL_RINGS = (0, 1, 2, 3)
DEGREE = 4
ITERATIONS = 25
MEMORY_ITERATIONS = 8  # the memory pass: past the continuation, when the best iterate is kept

# Memory of flight computers, drawn as reference lines (see the README for sources)
BUDGETS_MB = (  # (MB, label, label position along the axis: 0 left, 1 right)
    (128.0, "128 MB: RAD750 3U board", 0),
    (2048.0, "2 GB: Snapdragon 801 (Ingenuity)", 1),
)


def _peak_rss_mb():
    """Peak resident set size of this process so far [MB]."""
    import resource

    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 2**20 if sys.platform == "darwin" else r / 2**10  # bytes on macOS, kB on Linux


# ---------------------------------------------------------------------------
# Worker: one fit in this (fresh, single-threaded) process
# ---------------------------------------------------------------------------
def worker(case):
    sys.path.insert(0, HERE)
    from common import CACHE, bs

    d = np.load(os.path.join(CACHE, "resources_data.npz"))
    cloud = bs.PointCloud(d["points"], d["cov"])
    data_mb = (cloud.points.nbytes + cloud.cov.nbytes + cloud.info.nbytes) / 2**20
    if case["kind"] == "global":
        shape = bs.BezierShape.from_cloud(cloud, n_root=case["n_root"], degree=DEGREE)
        region = None
    else:
        local = bs.PointCloud(d["local_points"], d["local_cov"])
        shape = bs.BezierShape.load(os.path.join(CACHE, "itokawa_G1.npz"))
        for _ in range(2):  # the refinement of 04_local_update.py
            shape.refine(shape.leaves_near(local, ring=0))
        region = shape.leaves_near(local, ring=case["ring"])
        cloud = cloud + local
        data_mb = (cloud.points.nbytes + cloud.cov.nbytes + cloud.info.nbytes) / 2**20
    base = _peak_rss_mb()
    if case.get("memory"):  # second pass: trace the numpy arrays the fit allocates
        tracemalloc.start()  # (the factor is C memory: added from its size below)
        res = bs.fit(shape, cloud, continuity="G1", region=region, iterations=MEMORY_ITERATIONS)
        traced = tracemalloc.get_traced_memory()[1] / 2**20
        tracemalloc.stop()
        nnz = res.history[-1]["factor_nnz"]
        print("RESULT " + json.dumps({"arrays_mb": traced, "working_mb": traced + 12.0 * nnz / 2**20}),
              flush=True)
        return
    res = bs.fit(shape, cloud, continuity="G1", region=region, iterations=ITERATIONS)
    peak = _peak_rss_mb()
    h = res.history
    mean = lambda k: float(np.mean([r[k] for r in h]))
    out = {**case, "unknowns": h[-1]["unknowns"], "iterations": len(h),
           "n_points": int(len(cloud)), "n_leaves": int(shape.n_leaves),
           "seconds_total": float(sum(r["seconds"] for r in h)),
           "seconds_per_iteration": mean("seconds"), "t_assemble": mean("t_assemble"),
           "t_solve": mean("t_solve"), "t_project": mean("t_project"),
           "factor_nnz": h[-1]["factor_nnz"], "factor_mb": 12.0 * h[-1]["factor_nnz"] / 2**20,
           "data_mb": data_mb, "baseline_mb": base, "peak_mb": peak, "rss_working_mb": peak - base,
           "rms_z": res.rms}
    print("RESULT " + json.dumps(out), flush=True)


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def prepare():
    """Simulate the data once and store them, so the workers only load arrays."""
    from common import CACHE, itokawa, itokawa_survey, sim

    lu = __import__("04_local_update")
    body = itokawa()
    cloud, _ = itokawa_survey(body)
    faces = body.faces_in_cap(lu.SITE, lu.CAP_DEG)
    cfg = lu.CAMPAIGN
    stations = sim.cap_positions(cfg["n_obs"], cfg["range_m"], lu.SITE, 0.8 * lu.CAP_DEG, seed=3)
    lidar = sim.Lidar(sigma_range=cfg["sigma_range"], sigma_angle=cfg["sigma_angle"])
    local, _ = sim.simulate_scan(body, stations, lidar, cfg["n_points"], seed=2, faces=faces)
    np.savez(os.path.join(CACHE, "resources_data.npz"), points=cloud.points, cov=cloud.cov,
             local_points=local.points, local_cov=local.cov)
    if not os.path.exists(os.path.join(CACHE, "itokawa_G1.npz")):
        raise SystemExit("run 02_itokawa_global.py first (it saves the global G1 model)")


def _run_worker(case):
    env = {**os.environ, **SINGLE_THREAD}
    p = subprocess.run([sys.executable, os.path.abspath(__file__), "--worker", json.dumps(case)],
                       env=env, capture_output=True, text=True, cwd=HERE)
    for line in p.stdout.splitlines():
        if line.startswith("RESULT "):
            return json.loads(line[7:])
    raise RuntimeError(f"case {case} failed:\n{p.stderr[-2000:]}")


def run_case(case):
    """Timing pass (untraced), then memory pass (traced allocations), each in a fresh process."""
    return {**_run_worker(case), **_run_worker({**case, "memory": True})}


def plot(rows, path):
    """a) single-core time per iteration and its parts, b) working memory and factor size."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    import figstyle as FIG
    from bezshape import plotting as BP
    from common import FULL

    cases = {"global": ("Global fit", FIG.BLUE, "o"), "local": ("Local update", FIG.GREEN, "s")}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(FULL, 2.4), layout="constrained")
    for kind, (name, col, mk) in cases.items():
        rr = sorted((r for r in rows if r["kind"] == kind), key=lambda r: r["unknowns"])
        if not rr:
            continue
        n = np.array([r["unknowns"] for r in rr])
        kw = dict(color=col, marker=mk, ms=3.2, mfc="w", mew=0.8, lw=1.0)
        ax1.plot(n, [r["seconds_per_iteration"] for r in rr], ls="-", **kw)
        ax1.plot(n, [r["t_solve"] for r in rr], ls="--", **kw)
        ax1.plot(n, [r["t_project"] for r in rr], ls=":", **kw)
        ax2.plot(n, [r["working_mb"] for r in rr], ls="-", **kw)
        ax2.plot(n, [r["factor_mb"] for r in rr], ls="--", **kw)
    for mb, text, side in BUDGETS_MB:  # memory of flight computers, labelled above the line
        ax2.axhline(mb, color=FIG.GREY, lw=0.7, ls="-.", zorder=0)
        ax2.text(0.02 + 0.96 * side, mb * 1.12, text, transform=ax2.get_yaxis_transform(),
                 va="bottom", ha="right" if side else "left", fontsize=FIG.FS_SMALL, color=FIG.DARK)
    for ax in (ax1, ax2):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Unknowns  [-]")
        ax.grid(True, which="major", lw=0.3, alpha=0.5)
    ax1.set_ylabel("Single-Core Time per Iteration  [s]")
    ax2.set_ylabel("Memory  [MB]")
    ax2.set_ylim(1.0, 6000.0)
    ax1.set_title("a) Time: total, factorization + solve, projection", fontsize=FIG.FS_TEXT, loc="left")
    ax2.set_title("b) Memory: working (arrays + factor), sparse factor", fontsize=FIG.FS_TEXT, loc="left")
    h = [Line2D([], [], color=c, marker=m, ms=3.2, mfc="w", mew=0.8, lw=1.0) for _, c, m in cases.values()]
    h += [Line2D([], [], color=FIG.DARK, lw=1.0, ls=ls) for ls in ("-", "--", ":")]
    lab = [v[0] for v in cases.values()] + ["Total / working memory", "Factorization + solve / factor",
                                            "Projection of the points"]
    fig.legend(h, lab, loc="outside upper center", ncol=5, fontsize=FIG.FS_NOTE, frameon=False)
    FIG.fit_width(fig)
    FIG.save(fig, path[:-4] + ".png", dpi=220, bbox_inches="tight")  # for the README
    BP.savefig(fig, path)


def main():
    sys.path.insert(0, HERE)
    from common import fig_path, save_json

    prepare()
    cases = [{"kind": "global", "n_root": n} for n in GLOBAL_N_ROOT]
    cases += [{"kind": "local", "ring": r} for r in LOCAL_RINGS]
    rows = []
    for case in cases:
        r = run_case(case)
        rows.append(r)
        print(f"{r['kind']:6s} {case}: {r['unknowns']:6d} unknowns, {r['iterations']:2d} it, "
              f"{r['seconds_per_iteration']:.2f} s/it (solve {r['t_solve']:.2f}, project "
              f"{r['t_project']:.2f}, assemble {r['t_assemble']:.2f}), factor {r['factor_mb']:.1f} MB, "
              f"working {r['working_mb']:.0f} MB, data {r['data_mb']:.1f} MB", flush=True)
    save_json("resources", {"degree": DEGREE, "single_thread": True, "rows": rows})
    plot(rows, fig_path("resources.pdf"))


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--worker":
        worker(json.loads(sys.argv[2]))
    else:
        main()
