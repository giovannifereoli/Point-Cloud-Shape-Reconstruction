"""
Movie of the global Itokawa fit: the model at every iteration, from the reference
ellipsoid to the converged G1 surface, coloured by its signed distance to the truth.

Needs the iterations saved by 02_itokawa_global.py (results/cache/itokawa_G1_iterations.npz
and itokawa_G1.npz). Between iterations the control points are blended linearly, so
every frame is itself G1.

Writes
------
results/movies/itokawa_fit_G1.mp4   full resolution (ffmpeg)
results/movies/itokawa_fit_G1.gif   small preview (for the README)
"""

import os
import shutil

import matplotlib as mpl
import numpy as np

from common import CACHE, RESULTS, bs, itokawa, truth_samples

import figstyle as FIG
from bezshape import plotting as BP

CASE = "G1"
LIMIT = 1.5  # colour scale: +/- 1.5 m, as in itokawa_error.pdf (early iterations saturate)


def main():
    out_dir = os.path.join(RESULTS, "movies")
    os.makedirs(out_dir, exist_ok=True)
    shape = bs.BezierShape.load(os.path.join(CACHE, f"itokawa_{CASE}.npz"))
    it = np.load(os.path.join(CACHE, f"itokawa_{CASE}_iterations.npz"))
    snaps = list(it["cp"])
    history = [{"rms_z": r} for r in it["rms"]]
    P, _ = truth_samples(itokawa(), n=20000)

    def field(s, V, F):  # signed distance truth - model, averaged per face
        pr = bs.project(s, P)
        return BP.points_to_faces(V, F, pr.S, pr.distance)

    norm = mpl.colors.Normalize(-LIMIT, LIMIT)
    label = "Truth $-$ Model  [m]"
    title = "Global G$^1$ Fit of Itokawa"
    if shutil.which("ffmpeg"):
        BP.fit_movie(os.path.join(out_dir, f"itokawa_fit_{CASE}.mp4"), shape, snaps, history,
                     field, norm, label, cmap=FIG.CMAP_DIV, case=CASE, title=title)
    BP.fit_movie(os.path.join(out_dir, f"itokawa_fit_{CASE}.gif"), shape, snaps, history, field,
                 norm, label, cmap=FIG.CMAP_DIV, case=CASE, title=title, sub=3, hold=6, dpi=80,
                 fps=8, m=28)


if __name__ == "__main__":
    main()
