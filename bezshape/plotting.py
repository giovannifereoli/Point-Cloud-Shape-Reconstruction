"""
Figures of shape-fitting results in the repository figure style (`figstyle.py`).

Every function draws one figure at its printed width and writes a vector PDF through
`figstyle.save` (OneDrive-safe). Colours and dash patterns of the cases are fixed
once here (`CASE_COLOR`, `CASE_LS`) and shared by every figure:

    C0 stitching   BLUE        solid       (also: geometry-only fits)
    G1 stitching   VERMILLION  dashed
    Photometry     VIOLET      dotted
    Local update   GREEN       dash-dot
    Prior          PURPLE      dotted
    Truth          DARK grey   solid

Patch outlines (structure, not data) are drawn in WINE. 3-D scenes follow the
figstyle recipe: orthographic camera, Lambert-shaded front faces, explicit draw
order, crop fitted to the printed width with `figstyle.fit_3d`.

`figstyle` lives at the repository root; it must be importable (run from the root,
or install the repository with `pip install -e .`).
"""

import os
import shutil
import tempfile

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

import figstyle as FIG

__all__ = [
    "CASE_COLOR",
    "CASE_LS",
    "DEGREE_MARKER",
    "savefig",
    "set_axes_true_shape",
    "field_mesh",
    "shape_scene",
    "outline_handle",
    "points_to_faces",
    "mesh_section",
    "profile",
    "fit_movie",
    "convergence",
    "hp_study",
    "histograms",
    "latlon_row",
    "latlon_grid",
    "hillshade",
    "plan_maps",
]

CASE_COLOR = {"C0": FIG.BLUE, "G1": FIG.VERMILLION, "Photometry": FIG.VIOLET,
              "Local": FIG.GREEN, "Prior": FIG.PURPLE, "Geometry": FIG.BLUE, "Truth": FIG.DARK}
CASE_LS = {"C0": "-", "G1": "--", "Photometry": ":", "Local": "-.", "Prior": ":", "Geometry": "-",
           "Truth": "-"}
DEGREE_MARKER = {2: "v", 3: "s", 4: "o", 5: "D", 6: "^", 7: "p"}
OUTLINE = FIG.WINE  # patch boundaries


# ---------------------------------------------------------------------------
# Saving
# ---------------------------------------------------------------------------
def savefig(fig, path, width=None, **kw):
    """Crop to the printed width (default: the canvas width), write a PDF, close."""
    FIG.fit_width(fig, width)
    FIG.save(fig, path, bbox_inches="tight", **kw)
    plt.close(fig)


def set_axes_true_shape(ax, pts, pad=0.04):
    """Box aspect = data extents, so an elongated body is not stretched round."""
    lo, hi = np.min(pts, axis=0), np.max(pts, axis=0)
    span = np.maximum(hi - lo, 1e-9 * np.max(hi - lo))
    lo, hi = lo - pad * span, hi + pad * span
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_zlim(lo[2], hi[2])
    ax.set_box_aspect(hi - lo)


# ---------------------------------------------------------------------------
# 3-D scenes
# ---------------------------------------------------------------------------
def _face_normals(V, F):
    tri = V[F]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    return n / np.maximum(np.linalg.norm(n, axis=1), 1e-300)[:, None]


def field_mesh(V, F, values, cmap, norm, view=FIG.VIEW, cull=True, zorder=1):
    """
    Triangle mesh coloured by a per-face field, modulated by Lambert shading so that
    the relief still reads (the terrain recipe of the style guide), rasterised.
    `values=None` gives the plain stone mesh colour.
    """
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    nrm = _face_normals(V, F)
    front = nrm @ FIG.view_dir(*view) > 0.0 if cull else np.ones(len(F), dtype=bool)
    light = FIG.view_dir(view[0] + 30.0, view[1] + 35.0)
    lam = np.clip(np.abs(nrm[front] @ light) if not cull else nrm[front] @ light, 0.0, None)
    if values is None:
        rgb = np.outer(0.30 + 0.70 * lam, FIG.MESH_BASE)
    else:
        rgb = mpl.colormaps[cmap](norm(np.asarray(values)[front]))[:, :3]
        rgb = rgb * (0.50 + 0.50 * lam)[:, None]
    fc = np.column_stack([np.clip(rgb, 0.0, 1.0), np.ones(len(rgb))])
    mesh = Poly3DCollection(V[F[front]], facecolors=fc, edgecolors=fc, linewidths=0.15,
                            antialiased=False, zorder=zorder)
    mesh.set_rasterized(True)
    return mesh


def _visible_segments(shape, curves, V, F, view, lift):
    """
    Pieces of the patch boundaries a camera at `view` sees: a sample is kept when its
    normal faces the camera and nothing of the body lies in front of it (z-buffer on
    the tessellation vertices). Returns a list of (k, 3) polylines.
    """
    from .simulate import _visible

    n_c, n_s, _ = curves.shape
    if n_c == 0:
        return []
    P = curves.reshape(-1, 3)
    d = FIG.view_dir(*view)
    # normals of the boundary samples from the closest tessellation vertex normals
    vn = np.zeros_like(V)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    for k in range(3):
        np.add.at(vn, F[:, k], fn)
    vn /= np.maximum(np.linalg.norm(vn, axis=1), 1e-300)[:, None]
    from scipy.spatial import cKDTree

    near = cKDTree(V).query(P)[1]
    nP = vn[near]
    spacing = np.sqrt(np.sum(np.linalg.norm(fn, axis=1)) / 2.0 / len(V))
    ok = (nP @ d > 0.0) & _visible(P, nP, V, spacing, direction=d)
    ok = ok.reshape(n_c, n_s)
    P = (P + lift * nP).reshape(n_c, n_s, 3)  # lift the lines off the surface a little
    out = []
    for c in range(n_c):  # split every curve into runs of visible samples
        idx = np.flatnonzero(ok[c])
        if len(idx) < 2:
            continue
        for run in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1):
            if len(run) >= 2:
                out.append(P[c, run])
    return out


def _draw_shape(ax, shape, V, F, values, cmap, norm, view, outlines=True, highlight=None,
                highlight_color=None):
    """
    Shaded (field-coloured) surface and its visible patch outlines, in draw order.
    `outlines` is True (all patches), False/None (none), a boolean mask over the leaves,
    or a list of leaf keys whose outlines are drawn.
    """
    from mpl_toolkits.mplot3d.art3d import Line3DCollection

    ax.add_collection3d(field_mesh(V, F, values, cmap, norm, view=view, cull=shape.closed, zorder=1))
    if outlines is None or outlines is False:
        return
    size = np.max(np.ptp(V, axis=0))
    curves = shape.boundary_curves(n=16)
    shown = curves
    if outlines is not True:  # a subset of the leaves
        mask = np.asarray(outlines)
        if mask.dtype == bool and mask.shape == (shape.n_leaves,):
            sel = mask
        else:
            sel = np.zeros(shape.n_leaves, dtype=bool)
            sel[shape.leaf_index(list(outlines))] = True
        if not sel.any():
            return
        shown = curves.reshape(shape.n_leaves, 4, 16, 3)[sel].reshape(-1, 16, 3)
    segs = _visible_segments(shape, shown, V, F, view, lift=2e-3 * size)
    if segs:
        ax.add_collection3d(Line3DCollection(segs, colors=OUTLINE, linewidths=0.35, zorder=2))
    if highlight is not None and len(highlight):
        sel = np.zeros(shape.n_leaves, dtype=bool)
        sel[shape.leaf_index(highlight)] = True
        hc = curves.reshape(shape.n_leaves, 4, 16, 3)[sel].reshape(-1, 16, 3)
        segs = _visible_segments(shape, hc, V, F, view, lift=3e-3 * size)
        if segs:
            ax.add_collection3d(Line3DCollection(segs, colors=highlight_color or FIG.GREEN,
                                                 linewidths=0.9, zorder=3))


def points_to_faces(V, F, S, values, k=6):
    """Per-face field from values at surface points S: mean over the k nearest points."""
    from scipy.spatial import cKDTree

    _, nn = cKDTree(S).query(V[F].mean(axis=1), k=k)
    return np.mean(np.asarray(values)[nn], axis=1)


def shape_scene(path, shape, width, field=None, cmap=FIG.CMAP_SEQ, norm=None, label=None,
                outlines=True, highlight=None, highlight_color=None, mesh=None,
                view=FIG.VIEW, unit="m", handles=None, labels=None, m=None):
    """
    3-D scene of a BezierShape: shaded surface, optional field colours, patch outlines.

    Parameters
    ----------
    path : str
        Output PDF.
    shape : BezierShape
    width : float
        Printed width [in].
    field : callable or ndarray, optional
        Per-face values of the tessellation, or f(V, F, params) -> per-face values.
    cmap, norm, label :
        Colour map, normalisation and colour-bar label of the field.
    outlines : bool or leaves
        Draw the visible patch boundaries (WINE): all, none, or those of some leaves.
    highlight : leaves, optional
        Leaves whose boundaries are drawn thicker in `highlight_color`.
    mesh : (V, F), optional
        Draw this mesh instead of the tessellation (fields must then be per face of it).
    handles, labels : legend entries, placed above the scene.
    """
    if mesh is None:
        V, F, params = shape.tessellate(m, return_params=True)
    else:
        (V, F), params = mesh, None
    values = field(V, F, params) if callable(field) else field
    if values is not None and norm is None:
        norm = mpl.colors.Normalize(np.nanmin(values), np.nanmax(values))

    fig = plt.figure(figsize=(1.6 * width, 1.2 * width))
    ax = FIG.new_3d(fig, view=view)
    _draw_shape(ax, shape, V, F, values, cmap, norm, view, outlines, highlight, highlight_color)
    set_axes_true_shape(ax, V)
    FIG.style_3d(ax, labels=(f"$x$ [{unit}]", f"$y$ [{unit}]", f"$z$ [{unit}]"))

    decorations, cax, leg = [], None, None
    if values is not None:
        cax = fig.add_axes([0, 0, 0.02, 0.3])
        cb = fig.colorbar(mpl.cm.ScalarMappable(norm, cmap), cax=cax)
        cb.set_label(label or "", fontsize=FIG.FS_NOTE)
        cb.ax.tick_params(labelsize=FIG.FS_SMALL)
        cb.outline.set_linewidth(0.4)
        decorations.append(cax)
    if handles:
        leg = fig.legend(handles, labels, loc="lower center", ncol=len(handles), frameon=False,
                         fontsize=FIG.FS_NOTE, borderaxespad=0.0, handlelength=1.6)
        decorations.append(leg)

    def attach(bb):
        W, H = fig.get_size_inches()
        if cax is not None:  # colour bar right of the drawn box, 60 % of its height
            cax.set_position([(bb.x1 + 0.06) / W, (bb.y0 + 0.2 * bb.height) / H,
                              0.07 / W, 0.6 * bb.height / H])
        if leg is not None:  # legend centred just above the drawn box
            leg.set_bbox_to_anchor(((bb.x0 + 0.5 * bb.width) / W, (bb.y1 + 0.02) / H),
                                   transform=fig.transFigure)

    crop = FIG.fit_3d(fig, ax, width, attach, decorations=decorations)
    FIG.save(fig, path, bbox_inches=crop)
    plt.close(fig)


def outline_handle(color=OUTLINE, lw=0.6):
    """Legend handle of a patch-outline line."""
    return Line2D([], [], color=color, lw=lw)


# ---------------------------------------------------------------------------
# Line plots and histograms
# ---------------------------------------------------------------------------
def convergence(path, curves, width, ylabel="Normalized RMS Residual  [-]", ref=1.0):
    """
    Residual history of several fits.

    curves : dict label -> (case, y) or (case, x, y); the case selects colour and dashes.
    """
    fig, ax = plt.subplots(figsize=(width, 2.3))
    for lab, c in curves.items():
        case, *xy = c
        y = np.asarray(xy[-1])
        x = np.asarray(xy[0]) if len(xy) == 2 else np.arange(1, len(y) + 1)
        ax.plot(x, y, ls=CASE_LS.get(case, "-"), lw=0.9, marker="o", ms=3.4, label=lab,
                **FIG.marker(CASE_COLOR.get(case, FIG.DARK)))
    if ref is not None:
        ax.axhline(ref, color="0.35", lw=0.6, zorder=0)
    ax.set_yscale("log")
    ax.set_xlabel("Iteration  [-]")
    ax.set_ylabel(ylabel)
    ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(integer=True))
    FIG.legend_above(ax, ncol=min(len(curves), 3), fontsize=FIG.FS_NOTE)
    savefig(fig, path)


def _plain_log_ticks(axis):
    """Log axis labelled at 1, 2, 3, 5 x 10^k in plain numbers when it spans <= 2 decades."""
    lo, hi = axis.get_view_interval()
    if lo > 0 and np.log10(hi / lo) <= 2.0:
        axis.set_major_locator(mpl.ticker.LogLocator(base=10.0, subs=(1.0, 2.0, 3.0, 5.0)))
        axis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        axis.set_minor_formatter(mpl.ticker.NullFormatter())


def hp_study(path, rows, width, x="dof", y="err_rms", xlabel="Unknowns  [-]",
             ylabel="RMS Distance to Truth  [m]", noise=None):
    """
    Accuracy against model size for an hp sweep.

    rows : list of dicts with 'continuity', 'degree', 'n_root' and the x, y keys.
    Points of equal continuity and degree are joined (h-refinement); colour is the
    continuity, the marker the degree. `noise` draws the data 1-sigma as reference.
    """
    fig, ax = plt.subplots(figsize=(width, 2.6))
    conts = sorted({r["continuity"] for r in rows})
    degs = sorted({r["degree"] for r in rows})
    for c in conts:
        for p in degs:
            rr = sorted((r for r in rows if r["continuity"] == c and r["degree"] == p),
                        key=lambda r: r[x])
            if not rr:
                continue
            ax.plot([r[x] for r in rr], [r[y] for r in rr], ls=CASE_LS[c], lw=0.8,
                    marker=DEGREE_MARKER.get(p, "o"), ms=3.8, **FIG.marker(CASE_COLOR[c]))
    if noise is not None:
        ax.axhline(noise, color="0.55", lw=0.6, ls=":", zorder=0)
    ax.set_xscale("log")
    ax.set_yscale("log")
    _plain_log_ticks(ax.yaxis)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    h = [Line2D([], [], color=CASE_COLOR[c], ls=CASE_LS[c], lw=0.9) for c in conts]
    lab = [{"C0": "C$^0$", "G1": "G$^1$"}.get(c, c) for c in conts]
    h += [Line2D([], [], ls="none", marker=DEGREE_MARKER.get(p, "o"), ms=3.8, **FIG.marker("0.35"))
          for p in degs]
    lab += [f"$p={p}$" for p in degs]
    FIG.legend_above(ax, h, lab, ncol=min(len(h), 6), fontsize=FIG.FS_NOTE, columnspacing=0.8)
    savefig(fig, path)


def histograms(path, data, width, xlabel, bins=40, logx=False, logy=False, height=2.3,
               ylabel="Fraction of Samples  [-]", ref=None):
    """
    Overlaid normalised histograms (translucent fill plus outline).

    data : dict label -> (case, values).
    """
    fig, ax = plt.subplots(figsize=(width, height))
    allv = np.concatenate([np.asarray(v)[np.isfinite(v)] for _, v in data.values()])
    if logx:
        lo = np.percentile(allv[allv > 0], 0.1)
        edges = np.logspace(np.log10(lo), np.log10(allv.max()), bins + 1)
    else:
        edges = np.linspace(np.percentile(allv, 0.05), np.percentile(allv, 99.95), bins + 1)
    handles = []
    for lab, (case, v) in data.items():
        v = np.asarray(v)[np.isfinite(v)]
        w = np.full(len(v), 1.0 / len(v))
        handles.append(FIG.hist_step(ax, np.clip(v, edges[0], edges[-1]), edges,
                                     CASE_COLOR.get(case, FIG.DARK), label=lab, weights=w))
    if ref is not None:
        ax.axvline(ref, color="0.35", lw=0.6, zorder=0)
    if logx:
        ax.set_xscale("log")
        if np.log10(edges[-1] / edges[0]) <= 2.0:  # short range: label 1, 2, 5 x 10^k
            ax.xaxis.set_major_locator(mpl.ticker.LogLocator(base=10.0, subs=(1.0, 2.0, 5.0)))
            ax.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda x, _: f"{x:g}"))
        else:  # decades only
            ax.xaxis.set_major_locator(mpl.ticker.LogLocator(base=10.0, numticks=12))
        ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    if logy:
        ax.set_yscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    FIG.legend_above(ax, handles, [h.get_label() for h in handles], ncol=min(len(data), 3),
                     fontsize=FIG.FS_NOTE)
    savefig(fig, path)


# ---------------------------------------------------------------------------
# Longitude-latitude maps
# ---------------------------------------------------------------------------
def latlon_grid(shape, n_lon=181, n_lat=91):
    """
    Surface points on a longitude-latitude grid of a closed shape, in the directions
    of its reference-ellipsoid frame. Returns (lon, lat, S, leaf, u, v) with grids of
    shape (n_lat, n_lon).
    """
    from . import topology as tp

    lon = np.linspace(-180.0, 180.0, n_lon)
    lat = np.linspace(-90.0, 90.0, n_lat)
    LON, LAT = np.meshgrid(np.radians(lon), np.radians(lat))
    d = np.stack([np.cos(LAT) * np.cos(LON), np.cos(LAT) * np.sin(LON), np.sin(LAT)], -1).reshape(-1, 3)
    face, s, t = tp.direction_to_params(d)
    leaf, u, v = shape.locate(face, s, t)
    S = shape.evaluate(leaf, u, v)["S"]
    return lon, lat, S.reshape(n_lat, n_lon, 3), leaf, u, v


def latlon_row(path, fields, titles, width, label, cmap=FIG.CMAP_SEQ, norm=None, height=1.75,
               extra=None):
    """
    Row of longitude-latitude maps sharing one colour bar.

    fields : list of (lon, lat, F) with F of shape (n_lat, n_lon).
    extra : optional (field, title, label, cmap, norm) of a last map with its own bar
            (e.g. a signed difference on RdBu_r).
    """
    n = len(fields) + (extra is not None)
    fig, axes = plt.subplots(1, n, figsize=(width, height), sharex=True, sharey=True,
                             layout="constrained")
    axes = np.atleast_1d(axes)
    if norm is None:
        norm = mpl.colors.Normalize(min(np.nanmin(f[2]) for f in fields),
                                    max(np.nanmax(f[2]) for f in fields))
    for ax, (lon, lat, Fv), t in zip(axes, fields, titles):
        mm = ax.pcolormesh(lon, lat, Fv, norm=norm, cmap=cmap, shading="auto", rasterized=True)
        ax.set_title(t, fontsize=FIG.FS_TEXT, loc="left")
    cb = fig.colorbar(mm, ax=axes[: len(fields)], pad=0.015, fraction=0.03, shrink=0.9)
    cb.set_label(label, fontsize=FIG.FS_NOTE)
    cb.ax.tick_params(labelsize=FIG.FS_SMALL)
    cb.outline.set_linewidth(0.4)
    if extra is not None:
        (lon, lat, Fv), t, lab2, cmap2, norm2 = extra
        ax = axes[-1]
        mm = ax.pcolormesh(lon, lat, Fv, norm=norm2, cmap=cmap2, shading="auto", rasterized=True)
        ax.set_title(t, fontsize=FIG.FS_TEXT, loc="left")
        cb = fig.colorbar(mm, ax=ax, pad=0.015, fraction=0.06, shrink=0.9)
        cb.set_label(lab2, fontsize=FIG.FS_NOTE)
        cb.ax.tick_params(labelsize=FIG.FS_SMALL)
        cb.outline.set_linewidth(0.4)
    for ax in axes:
        ax.set_aspect("equal")
        ax.set_xticks([-180, -90, 0, 90, 180])
        ax.set_yticks([-90, 0, 90])
        ax.grid(color="0.25", lw=0.3, alpha=0.35)
        ax.set_xlabel("Longitude  [deg]")
    axes[0].set_ylabel("Latitude  [deg]")
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.03, wspace=0.04, hspace=0.04)
    savefig(fig, path)


# ---------------------------------------------------------------------------
# Plan-view maps of an open surface (terrain)
# ---------------------------------------------------------------------------
def hillshade(V, F, azimuth=315.0, elevation=45.0, up=(0.0, 0.0, 1.0), ambient=0.45):
    """
    Lambert shading factor per face, in [ambient, 1], for a light at (azimuth,
    elevation) [deg] above the plane normal to `up` (the usual map hillshade).
    """
    up = np.asarray(up, float) / np.linalg.norm(up)
    e1 = np.cross(up, [0.0, 1.0, 0.0] if abs(up[1]) < 0.9 else [1.0, 0.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(up, e1)
    az, el = np.radians(azimuth), np.radians(elevation)
    light = np.cos(el) * (np.sin(az) * e1 + np.cos(az) * e2) + np.sin(el) * up
    n = _face_normals(V, F)
    n *= np.sign(n @ up)[:, None]  # facets of a terrain may be inconsistently oriented
    return ambient + (1.0 - ambient) * np.clip(n @ light, 0.0, 1.0)


def plan_maps(path, xy, F, panels, width, ncols=None, outlines=None):
    """
    Grid of top-down maps of an open surface, one per panel, each with its colour bar.

    xy : (n, 2) map coordinates of the tessellation vertices.
    F : (m, 3) faces shown (e.g. only those within reach of the data).
    panels : list of dicts with keys
        value  per-face field;              title  panel title;
        label  colour-bar label;            cmap, norm  colour map and normalisation;
        shade  optional per-face factor (hillshade) multiplying the colours;
        ticks, ticklabels  optional colour-bar ticks (e.g. for a discrete field);
        outlines  bool, draw the polylines `outlines` on this panel.
    ncols : panels per row (default: all in one row, 2 x 2 for four panels).
    outlines : optional list of (k, 2) polylines in map coordinates.
    """
    from matplotlib.collections import LineCollection, PolyCollection

    n = len(panels)
    ncols = ncols or (2 if n == 4 else n)
    nrows = int(np.ceil(n / ncols))
    lo, hi = xy[F].reshape(-1, 2).min(axis=0), xy[F].reshape(-1, 2).max(axis=0)
    aspect = (hi[1] - lo[1]) / (hi[0] - lo[0])
    height = nrows * (width / ncols * aspect + 0.55)  # square-ish maps plus a colour bar under each
    fig, axes = plt.subplots(nrows, ncols, figsize=(width, height), sharex=True, sharey=True,
                             layout="constrained", squeeze=False)
    tris = xy[F]
    for k, ax in enumerate(axes.ravel()):
        if k >= n:
            ax.set_visible(False)
            continue
        pn = panels[k]
        norm = pn.get("norm") or mpl.colors.Normalize(np.nanmin(pn["value"]), np.nanmax(pn["value"]))
        cmap = pn.get("cmap", FIG.CMAP_SEQ)
        cmap = mpl.colormaps[cmap] if isinstance(cmap, str) else cmap
        rgba = cmap(norm(pn["value"]))
        if pn.get("shade") is not None:
            rgba[:, :3] *= np.asarray(pn["shade"])[:, None]
        ax.add_collection(PolyCollection(tris, facecolors=rgba, edgecolors="face", linewidths=0.05,
                                         rasterized=True))
        if pn.get("outlines") and outlines:
            ax.add_collection(LineCollection(outlines, colors=OUTLINE, linewidths=0.3, alpha=0.8))
        ax.set_title(pn.get("title", ""), fontsize=FIG.FS_TEXT, loc="left")
        sm = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
        cb = fig.colorbar(sm, ax=ax, location="bottom", fraction=0.06, pad=0.02, aspect=30)
        if pn.get("ticks") is not None:
            cb.set_ticks(pn["ticks"], labels=pn.get("ticklabels"))
        elif isinstance(norm, mpl.colors.LogNorm):
            cb.ax.xaxis.set_major_locator(mpl.ticker.LogLocator(base=10.0, subs=(1.0, 2.0, 5.0)))
            cb.ax.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
            cb.ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
        cb.set_label(pn.get("label", ""), fontsize=FIG.FS_NOTE)
        cb.ax.tick_params(labelsize=FIG.FS_SMALL)
        cb.outline.set_linewidth(0.4)
        ax.set_xlim(lo[0], hi[0])
        ax.set_ylim(lo[1], hi[1])
        ax.set_aspect("equal")
        if k // ncols == nrows - 1 or k + ncols >= n:
            ax.set_xlabel("$x$  [m]")
        if k % ncols == 0:
            ax.set_ylabel("$y$  [m]")
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02, wspace=0.03, hspace=0.03)
    savefig(fig, path)
    return fig


# ---------------------------------------------------------------------------
# Sections with formal error bands
# ---------------------------------------------------------------------------
def mesh_section(V, F, axis=2, value=0.0):
    """Segments (k, 2, 3) where the plane x[axis] = value cuts a triangle mesh."""
    d = V[:, axis] - value
    segs = []
    for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        # triangles where vertex a is alone on its side of the plane
        da, db, dc = d[F[:, a]], d[F[:, b]], d[F[:, c]]
        sel = (np.sign(da) != np.sign(db)) & (np.sign(da) != np.sign(dc)) & (np.sign(db) == np.sign(dc))
        if not sel.any():
            continue
        A, B, C = V[F[sel, a]], V[F[sel, b]], V[F[sel, c]]
        tb = (da[sel] / (da[sel] - db[sel]))[:, None]
        tc = (da[sel] / (da[sel] - dc[sel]))[:, None]
        segs.append(np.stack([A + tb * (B - A), A + tc * (C - A)], axis=1))
    return np.concatenate(segs) if segs else np.zeros((0, 2, 3))


def profile(path, width, truth_segs, model_segs, points, angle, diff, sigma, case="G1",
            plane=(0, 1), unit="m", height=4.2, k_sigma=(1, 2, 3)):
    """
    A section of the model with its formal error bars against the truth.

    Top: the section (truth, model, measured points near the plane). Bottom: truth minus
    model along the model normal at each truth sample of the section, against the
    azimuth in the section plane, over grey bands of the formal (noise-only) 1, 2 and
    3 sigma of the model surface.

    truth_segs, model_segs : (k, 2, 3) section segments; points : (n, 3) data near the
    plane; angle [deg], diff [length], sigma [length] : per truth sample.
    """
    from matplotlib.collections import LineCollection

    i, j = plane
    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(width, height), layout="constrained",
                                   gridspec_kw={"height_ratios": (1.25, 1.0)})
    col = CASE_COLOR[case]
    ax0.plot(points[:, i], points[:, j], ".", ms=1.2, color=FIG.GREY, rasterized=True, zorder=1)
    ax0.add_collection(LineCollection(truth_segs[:, :, [i, j]], colors=FIG.TRUTH, lw=0.9, zorder=2))
    ax0.add_collection(LineCollection(model_segs[:, :, [i, j]], colors=col, lw=0.8,
                                      linestyles=CASE_LS[case], zorder=3))
    ax0.set_aspect("equal")
    ax0.autoscale_view()
    ax0.set_xlabel(f"$x$  [{unit}]")
    ax0.set_ylabel(f"$y$  [{unit}]")
    ax0.grid(False)
    h0 = [Line2D([], [], ls="none", marker=".", ms=4, color=FIG.GREY),
          Line2D([], [], color=FIG.TRUTH, lw=0.9), Line2D([], [], color=col, lw=0.8, ls=CASE_LS[case])]
    FIG.legend_above(ax0, h0, ["Lidar Points Near the Plane", "Truth Section",
                               {"G1": "G$^1$ Model", "C0": "C$^0$ Model"}.get(case, case)],
                     ncol=3, fontsize=FIG.FS_NOTE)

    o = np.argsort(angle)
    a, dd, sg = np.asarray(angle)[o], np.asarray(diff)[o], np.asarray(sigma)[o]
    # smooth sigma along the section for the bands (it varies over a patch, not per point)
    w = max(3, len(sg) // 150)
    sgs = np.convolve(np.pad(sg, w, mode="wrap"), np.ones(2 * w + 1) / (2 * w + 1), "same")[w:-w]
    for k, g in zip(sorted(k_sigma, reverse=True), ("0.95", "0.91", "0.86")):
        ax1.fill_between(a, -k * sgs, k * sgs, color=g, lw=0, zorder=0)
    ax1.axhline(0.0, color="0.35", lw=0.6, zorder=1)
    ax1.plot(a, dd, "o", ms=1.8, mec="none", color=col, alpha=0.8, rasterized=True, zorder=2)
    frac = [np.mean(np.abs(dd) <= k * sg) for k in k_sigma]
    ax1.set_xlim(-180, 180)
    ax1.set_xticks(np.arange(-180, 181, 45))
    lim = np.percentile(np.abs(dd), 99.5) * 1.15
    ax1.set_ylim(-lim, lim)
    ax1.set_xlabel("Azimuth in the Section Plane  [deg]")
    ax1.set_ylabel(f"Truth $-$ Model  [{unit}]")
    from matplotlib.patches import Patch

    h1 = [Line2D([], [], ls="none", marker="o", ms=3, mec="none", color=col),
          (Patch(fc="0.86"), Patch(fc="0.91"), Patch(fc="0.95"))]
    l1 = ["Truth $-$ Model Along the Normal",
          "Formal 1$\\sigma$, 2$\\sigma$, 3$\\sigma$ (" + ", ".join(f"{100 * f:.0f}" for f in frac) + " % Inside)"]
    FIG.legend_above(ax1, h1, l1, ncol=2, fontsize=FIG.FS_NOTE, handlelength=2.4)
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.03, wspace=0.04, hspace=0.04)
    savefig(fig, path)
    return frac


# ---------------------------------------------------------------------------
# Movie of a fit
# ---------------------------------------------------------------------------
def fit_movie(path, shape, snapshots, history, field_fn, norm, label, cmap=FIG.CMAP_DIV,
              case="G1", fps=12, sub=6, hold=10, width=7.0, dpi=160, m=40, spin=60.0,
              view=FIG.VIEW, unit="m", title=None):
    """
    Movie (MP4 with ffmpeg, else animated GIF) of a fit: the model at every iteration,
    coloured by a field, next to its convergence curve.

    shape : BezierShape with the leaf layout of the snapshots (its control points are
        overwritten frame by frame).
    snapshots : list of control-point arrays (n_cp, 3): the start and every iteration.
    history : list of FitResult.history records (one per iteration).
    field_fn : f(shape, V, F) -> per-face values (e.g. signed distance to a truth).
    sub : frames interpolated between consecutive iterations (control points blend
        linearly, so every frame keeps the continuity of the fit).
    hold : extra frames on the first and last state; spin : degrees of azimuth the
        camera turns over the movie.
    """
    from matplotlib.animation import FFMpegWriter, PillowWriter

    states = [(0.0, snapshots[0])]
    for k in range(1, len(snapshots)):
        for f in np.linspace(0.0, 1.0, sub + 1)[1:]:
            states.append((k - 1 + f, (1.0 - f) * snapshots[k - 1] + f * snapshots[k]))
    states = [states[0]] * hold + states + [states[-1]] * hold
    rms = [h["rms_z"] for h in history]

    fig = plt.figure(figsize=(width, 0.46 * width))
    ax3 = FIG.new_3d(fig, rect=(0.0, 0.12, 0.62, 0.8), view=view)
    axc = fig.add_axes((0.68, 0.17, 0.29, 0.62))
    cax = fig.add_axes((0.17, 0.09, 0.28, 0.022))
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm, cmap), cax=cax, orientation="horizontal")
    cb.set_label(label, fontsize=FIG.FS_NOTE)
    cb.ax.tick_params(labelsize=FIG.FS_SMALL)
    cb.outline.set_linewidth(0.4)
    col = CASE_COLOR[case]
    axc.plot(np.arange(1, len(rms) + 1), rms, ls=CASE_LS[case], lw=0.9, marker="o", ms=3.0,
             **FIG.marker(col))
    axc.axhline(1.0, color="0.35", lw=0.6, zorder=0)
    axc.set_yscale("log")
    axc.yaxis.set_major_locator(mpl.ticker.LogLocator(subs=(1.0, 2.0, 5.0)))
    axc.yaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%g"))
    axc.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    axc.set_xlabel("Iteration  [-]")
    axc.set_ylabel("Normalized RMS Residual  [-]")
    axc.xaxis.set_major_locator(mpl.ticker.MaxNLocator(integer=True))
    (dot,) = axc.plot([], [], "o", ms=7, mfc="none", mec=FIG.WINE, mew=1.0, zorder=5)
    txt = fig.text(0.30, 0.95, "", ha="center", va="top", fontsize=FIG.FS_LABEL)
    if title:
        fig.text(0.835, 0.95, title, ha="center", va="top", fontsize=FIG.FS_LABEL)

    V0, F = shape.tessellate(m)
    box = (V0.min(axis=0), V0.max(axis=0))
    writer = FFMpegWriter(fps=fps, bitrate=4000) if path.endswith(".mp4") else PillowWriter(fps=fps)
    # encode into a local temporary file, then copy: synced folders (OneDrive) can time
    # out while the encoder seeks back into the file
    tmpdir = tempfile.mkdtemp()
    tmp = os.path.join(tmpdir, os.path.basename(path))
    with writer.saving(fig, tmp, dpi):
        for n, (t, cp) in enumerate(states):
            shape.set_cp(cp)
            V, _ = shape.tessellate(m)
            ax3.cla()
            v = (view[0], view[1] + spin * n / max(len(states) - 1, 1))
            ax3.view_init(*v)
            _draw_shape(ax3, shape, V, F, field_fn(shape, V, F), cmap, norm, v, outlines=True)
            set_axes_true_shape(ax3, np.vstack(box))
            ax3.set_box_aspect(box[1] - box[0], zoom=1.3)
            ax3.set_axis_off()  # the view spins: axes and ticks would jump from frame to frame
            it = int(np.ceil(t - 1e-9))
            txt.set_text("Start (Reference Ellipsoid)" if it == 0 else f"Iteration {it}")
            if it >= 1:
                dot.set_data([it], [rms[it - 1]])
            writer.grab_frame()
    plt.close(fig)
    with open(tmp, "rb") as f:
        FIG._write_bytes(path, f.read())
    shutil.rmtree(tmpdir, ignore_errors=True)
    shape.set_cp(snapshots[-1])
