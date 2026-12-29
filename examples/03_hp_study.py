"""
hp study on Itokawa: shape error against the number of unknowns.

Same survey as 02_itokawa_global.py; uniform models with n_root in {2, 4, 8, 12} root
patches per face side (h) and degree p in {3, 4, 5}, stitched C0 or G1.

Writes
------
results/hp_study.json
results/figures/itokawa_hp.pdf     RMS distance to the truth against the unknowns
results/figures/itokawa_time.pdf   wall time against the unknowns
"""

import numpy as np

from common import HALF, Timer, bs, fig_path, itokawa, itokawa_survey, save_json, summarize, \
    truth_errors, truth_samples

from bezshape import plotting as BP

H_LEVELS = (2, 4, 8, 12)
DEGREES = (3, 4, 5)


def main():
    body = itokawa()
    cloud, _ = itokawa_survey(body)
    P, N = truth_samples(body)
    rows = []
    for cont in ("C0", "G1"):
        for p in DEGREES:
            for n_root in H_LEVELS:
                shape = bs.BezierShape.from_cloud(cloud, n_root=n_root, degree=p)
                with Timer() as t:
                    res = bs.fit(shape, cloud, continuity=cont, iterations=25)
                row = {"continuity": cont, "degree": p, "n_root": n_root,
                       "n_leaves": shape.n_leaves, "dof": 3 * shape.c0_basis().n_master,
                       "seconds": t.seconds, "iterations": len(res.history), "rms_z": res.rms,
                       **summarize(truth_errors(shape, P, N))}
                rows.append(row)
                print(f"{cont} p={p} n_root={n_root:2d}: {row['dof']:6d} unknowns, truth RMS "
                      f"{row['err_rms']:.3f} m, normalised RMS {row['rms_z']:.3f}, "
                      f"{t.seconds:.1f} s", flush=True)
    save_json("hp_study", {"rows": rows, "sigma_iso_median": float(np.median(cloud.sigma_iso))})

    BP.hp_study(fig_path("itokawa_hp.pdf"), rows, HALF)
    BP.hp_study(fig_path("itokawa_time.pdf"), rows, HALF, y="seconds",
                ylabel="Wall Time  [s]")


if __name__ == "__main__":
    main()
