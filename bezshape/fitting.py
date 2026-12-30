"""
Least-squares fit of a `BezierShape` to point clouds with per-point covariance.

Objective
---------
For measured points x_k with covariances Sigma_k, foot points S(u_k, v_k) and
outward normals n_k, the fit minimises over the control points x (and, with
photometry, the albedo controls a)

    J = sum_k r_k^T W_k r_k                                  data, r_k = x_k - S(u_k, v_k)
      + lambda sum_l h_l^-2 |x_l - x_l^ref|^2_K               bending of the change (thin plate)
      + lambda sum_e kappa_e |C_e (x - x^ref)|^2               bending across C0 patch edges
      + eps    sum_l h_l^2  |x_l - x_l^ref|^2_M               small pull to the reference
      + sum_j (I_j - A R(n_j))^2 / sigma_j^2 + (albedo terms) optional photometry

subject to C0 (exact, through x = Z y) and optionally G1 (C Z y = 0).

Weights. Eliminating the foot-point parameters to first order (the Gauss-Newton
step of the full problem in (x, u, v)) leaves only the normal component of the
residual, with the Mahalanobis normal variance:

    W_k = n_k n_k^T / (n_k^T Sigma_k n_k) + tau Sigma_k^-1 .

The first term is the exact point-to-plane information of an anisotropic point;
the small tau term (`damping`) keeps tangential sliding of the parameterisation in
check. A start from the radial parameterisation uses the plain point-to-point
weight Sigma_k^-1 for its first iteration.

Each outer iteration: weights at the current foot points -> sparse normal
equations -> constrained solve -> new foot points (`projection.project`). The fit
stops when the normalised RMS residual stops changing.

Global and local
----------------
With `region` (a set of leaves) only the control points whose influence is
confined to those leaves are free; everything else is held fixed. The leaves
outside the region do not change at all, and the continuity across the region
boundary (C0, and G1 if requested) still holds exactly, because the fixed
control points enter the constraints as known values. The cost scales with the
size of the region.

Regularisation scale
--------------------
`smoothing` is a cut-off length l_c in face-parameter units (a cube face is 1
wide): lambda = w l_c^4 with w the data information per unit face area, so
corrections with wavelength above ~l_c follow the data and shorter ones are
damped, independently of the number of points. `ridge` is relative to w.

w is part of the prior: the first fit of a shape computes it from its data and
stores it (`BezierShape.info_density`); later fits of the same shape, global or
local, reuse it. A local campaign with denser data then resolves finer detail
where it has data (the data outweigh the same prior) instead of raising the
smoothing with its own information density, and a local update solves the same
problem as a global re-fit would.

The thin-plate energy is a sum over patches, so with C0 stitching a crease along a
patch edge would cost nothing and poorly observed edges fold. The edge term closes
this gap as in C0 interior-penalty methods for fourth-order problems: C_e are the
linear G1 rows of edge e (the jump of the cross-boundary derivative, a second
difference of the control net across the edge), weighted kappa_e = 4 q^2 (q - 1) /
((q + 1) h_e^2) so that a jump costs what the same second difference costs inside a
patch of degree q and size h_e. It is soft: data that call for a crease get one.
With G1 stitching the term vanishes on the constraint set and is not added.
"""

import time
from dataclasses import dataclass, field, replace

import numpy as np
import scipy.sparse as sp

from . import bernstein as bz
from .photometry import jacobian_rows, photometric_terms
from .projection import Projection, project, radial_params
from .solvers import solve_constrained

__all__ = ["FitOptions", "FitResult", "fit", "residual_stats", "adapt", "normal_sigma"]


@dataclass
class FitOptions:
    """
    Options of `fit` (any of them can also be passed to `fit` as keywords).

    continuity : "C0" | "G1"
        C0: positions continuous across patches. G1: tangent planes too (C1 away from
        the 8 cube corners).
    smoothing : float
        Thin-plate cut-off length in face units (0 disables bending regularisation).
    smoothing_start : float
        Continuation: the cut-off starts here and halves every iteration down to
        `smoothing`, so the surface approaches the data smoothly before it is allowed to
        bend (prevents folds when the start is far from the data). None disables.
    ridge : float
        Weight of the L2 pull towards the reference shape, relative to the data.
    crease : float
        Weight of the bending penalty across C0 patch edges, relative to the thin-plate
        energy inside the patches (1: as if the edge were interior; 0: free creases).
    damping : float
        Tangential point-to-point fraction tau in W_k.
    iterations : int
        Maximum outer iterations.
    tol : float
        Relative change of the normalised RMS residual that stops the iterations.
    robust : None | "huber" | "cauchy"
        Down-weighting of outliers (iteratively reweighted least squares).
    robust_k : float
        Threshold of the robust loss, in normalised residual units.
    init : "auto" | "radial" | "project"
        Start parameterisation; auto = radial for an untouched reference shape.
    albedo_smoothing, albedo_ridge : float
        As smoothing and ridge, for the albedo field of a photometric fit.
    photo_robust_k : float
        Huber threshold of the photometric residuals (shadow-edge and other gross
        errors would otherwise fold the surface); 0 disables.
    photo_damping : float
        Levenberg-Marquardt factor of the photometric Gauss-Newton step: mu diag(J^T J)
        is added to the normal equations, pulling towards the current iterate.
    geometry_first : bool
        With photometry, first converge the geometry-only fit, then add the photometric
        terms (stage 2 is regularised towards the stage-1 shape). Starting the
        photometric Gauss-Newton far from the solution can fold the surface.
    verbose : bool
    """

    continuity: str = "C0"
    smoothing: float = 0.01
    smoothing_start: float = 0.1
    ridge: float = 1e-5
    crease: float = 1.0
    damping: float = 0.05
    iterations: int = 12
    tol: float = 1e-3
    robust: str = None
    robust_k: float = 3.0
    init: str = "auto"
    albedo_smoothing: float = 0.05
    albedo_ridge: float = 1e-3
    photo_robust_k: float = 3.0
    photo_damping: float = 1.0
    geometry_first: bool = True
    verbose: bool = False


@dataclass
class FitResult:
    """
    Outcome of `fit`.

    Attributes
    ----------
    history : list of dict
        Per iteration: 'rms_z' (normalised normal residual RMS), 'rms_d' (normal
        distance RMS), 'n' (points used), 'seconds', and photometric 'rms_photo'.
    projection : Projection
        Final foot points of all cloud points.
    used : ndarray (N,) bool
        Points inside the fitted region (and inside an open surface).
    z : ndarray (N,)
        Normalised normal residuals n.(x - S) / sqrt(n^T Sigma n).
    weights : ndarray (N,)
        Final robust weights (ones without robust loss).
    leaf_rms, leaf_count : ndarray (n_leaves,)
        Normalised residual RMS and number of points per leaf.
    system : dict
        Final factorised normal equations, for `normal_sigma`.
    """

    history: list
    projection: Projection
    used: np.ndarray
    z: np.ndarray
    weights: np.ndarray
    leaf_rms: np.ndarray
    leaf_count: np.ndarray
    system: dict = field(repr=False, default=None)
    options: FitOptions = None
    photometry: dict = None
    selected: int = None

    @property
    def final(self):
        """History record of the returned iterate."""
        return self.history[(self.selected or len(self.history)) - 1]

    @property
    def rms(self):
        """Normalised RMS residual of the returned iterate (about 1 when fit to the noise)."""
        return self.final["rms_z"]

    def summary(self):
        h = self.final
        s = (f"{len(self.history)} iterations (kept {h['it']}), {h['n']} points, normalised RMS {h['rms_z']:.3f}, "
             f"normal-distance RMS {h['rms_d']:.4g}")
        if "rms_photo" in h:
            s += f", photometric RMS {h['rms_photo']:.3f}"
        return s


# ---------------------------------------------------------------------------
# Assembly of the sparse normal equations
# ---------------------------------------------------------------------------
class _Assembly:
    """
    Collects dense per-leaf blocks into sparse normal equations.

    Geometry unknowns are all control points in interleaved order (3 cp + c); the
    albedo unknowns (optional) are the scalar control values (cp).
    """

    def __init__(self, shape, albedo=False):
        self.shape = shape
        self.n3 = 3 * shape.n_cp
        self.blocks = {"gg": [], "ga": [], "aa": []}
        self.g = np.zeros(self.n3)
        self.ga = np.zeros(shape.n_cp) if albedo else None

    def _gidx(self, leaf):
        o, nb = self.shape.offset[leaf], (self.shape.degree[leaf] + 1) ** 2
        return 3 * o + np.arange(3 * nb), o + np.arange(nb)

    def add(self, leaf, Hgg=None, gg=None, Hga=None, Haa=None, ga=None):
        gi, ai = self._gidx(leaf)
        if Hgg is not None:
            self.blocks["gg"].append((gi, gi, Hgg))
        if gg is not None:
            self.g[gi] += gg
        if Hga is not None:
            self.blocks["ga"].append((gi, ai, Hga))
        if Haa is not None:
            self.blocks["aa"].append((ai, ai, Haa))
        if ga is not None:
            self.ga[ai] += ga

    def _sparse(self, name, shape):
        bl = self.blocks[name]
        if not bl:
            return sp.csr_matrix(shape)
        rows = np.concatenate([np.repeat(r, len(c)) for r, c, _ in bl])
        cols = np.concatenate([np.tile(c, len(r)) for r, c, _ in bl])
        vals = np.concatenate([H.ravel() for _, _, H in bl])
        return sp.csr_matrix((vals, (rows, cols)), shape=shape)

    def matrices(self):
        Hgg = self._sparse("gg", (self.n3, self.n3))
        if self.ga is None:
            return Hgg, self.g
        n = self.shape.n_cp
        Hga = self._sparse("ga", (self.n3, n))
        Haa = self._sparse("aa", (n, n))
        H = sp.bmat([[Hgg, Hga], [Hga.T, Haa]], format="csr")
        return H, np.concatenate([self.g, self.ga])


def _groups(leaf):
    """(leaf, rows) for every distinct leaf in `leaf`."""
    order = np.argsort(leaf, kind="stable")
    ls, start = np.unique(leaf[order], return_index=True)
    return zip(ls, np.split(order, start[1:]))


def _add_points(asm, shape, leaf, u, v, W, X, chunk=4096):
    """
    Point-to-surface data blocks: H = sum B^T W B, g = sum B^T W x per leaf.

    Leaf by leaf, in chunks of at most `chunk` points, so the working memory does not
    grow with the size of the cloud.
    """
    WX = np.einsum("kcd,kd->kc", W, X)
    for l, rows in _groups(leaf):
        p = int(shape.degree[l])
        nb = (p + 1) ** 2
        H = np.zeros((9 * nb, nb))
        g = np.zeros((nb, 3))
        for c0 in range(0, len(rows), chunk):
            r = rows[c0:c0 + chunk]
            B = bz.tensor_basis(p, u[r], v[r])["B"]
            # B_ka W_k[c, d] as rows of length 9 nb (index a, c, d); one BLAS product
            BW = (B[:, :, None, None] * W[r][:, None, :, :]).reshape(len(r), 9 * nb)
            H += BW.T @ B
            g += B.T @ WX[r]
        # H[a, c, b, d] = sum_k B_ka W_k[c, d] B_kb, in interleaved (a, c) x (b, d) order
        H = H.reshape(nb, 3, 3, nb).transpose(0, 1, 3, 2).reshape(3 * nb, 3 * nb)
        asm.add(l, Hgg=H, gg=g.ravel())


def _add_regularisation(asm, shape, leaves, lam, eps, x_ref, scalar=False):
    """Thin-plate (lam / h^2) and L2 (eps h^2) penalties on x - x_ref per leaf."""
    h = shape.leaf_h
    for l in leaves:
        p = int(shape.degree[l])
        K = lam / h[l] ** 2 * bz.thin_plate_matrix(p) + eps * h[l] ** 2 * bz.mass_matrix(p)
        o, nb = shape.offset[l], (p + 1) ** 2
        if scalar:
            ref = x_ref[o:o + nb]
            asm.add(l, Haa=K, ga=K @ ref)
        else:
            Kb = np.kron(K, np.eye(3))
            ref = x_ref[3 * o:3 * (o + nb)]
            asm.add(l, Hgg=Kb, gg=Kb @ ref)


def _crease_matrix(shape):
    """
    Edge bending penalty C^T diag(kappa) C (n_cp x n_cp, one coordinate): the G1 rows
    of every contact, weighted like the thin-plate energy of a patch (module notes).
    """
    C = shape.g1_matrix()
    kappa = []
    for c in shape.contacts():  # same row order as continuity.g1_matrix
        q = int(max(shape.degree[c.leaf_a], shape.degree[c.leaf_b]))
        h = min(shape.leaf_h[c.leaf_a], shape.leaf_h[c.leaf_b])
        kappa.append(np.full(q + 1, 4.0 * q**2 * (q - 1) / ((q + 1) * h**2)))
    if not kappa:
        return sp.csr_matrix((shape.n_cp, shape.n_cp))
    return (C.T @ sp.diags(np.concatenate(kappa)) @ C).tocsr()


def _add_photometry(asm, shape, data, idx, proj, terms, x_cur, a_cur, weights, mu):
    """
    Damped Gauss-Newton blocks of the photometric residuals (geometry, albedo, cross).

    `weights` are robust factors per observation; `mu` the Levenberg-Marquardt factor:
    mu diag(J^T W J) is added with the matching pull towards the current iterate.
    """
    leaf, u, v = proj.leaf[idx], proj.u[idx], proj.v[idx]
    w = weights / data.sigma[idx] ** 2
    I_obs = data.reflectance[idx]
    for p in np.unique(shape.degree[leaf]):
        sel = np.flatnonzero(shape.degree[leaf] == p)
        Jg, Ja = jacobian_rows(int(p), u[sel], v[sel], terms, idx[sel])
        nb = Ja.shape[1]
        for l, rows in _groups(leaf[sel]):
            r = sel[rows]
            o = shape.offset[l]
            G, A = Jg[rows], Ja[rows]
            ww = w[r]
            # linearised model: I ~ I0 + G (x - x0) + A (a - a0), and A a0 = I0
            xl, al = x_cur[3 * o:3 * (o + nb)], a_cur[o:o + nb]
            ytil = I_obs[r] + G @ xl
            Hgg, Haa = (G * ww[:, None]).T @ G, (A * ww[:, None]).T @ A
            Dg, Da = mu * np.diag(Hgg), mu * np.diag(Haa)
            asm.add(l, Hgg=Hgg + np.diag(Dg), gg=(G * ww[:, None]).T @ ytil + Dg * xl,
                    Hga=(G * ww[:, None]).T @ A, Haa=Haa + np.diag(Da),
                    ga=(A * ww[:, None]).T @ ytil + Da * al)


def _robust_weights(z, kind, k):
    a = np.abs(z)
    if kind == "huber":
        return np.where(a <= k, 1.0, k / np.maximum(a, 1e-300))
    if kind == "cauchy":
        return 1.0 / (1.0 + (a / k) ** 2)
    raise ValueError(f"unknown robust loss {kind!r}")


def _initial_projection(shape, X):
    """Foot points from the radial parameterisation of the reference frame."""
    face, s, t = radial_params(shape, X)
    leaf, u, v = shape.locate(face, s, t)
    ev = shape.evaluate(leaf, u, v, order=1)
    N = np.cross(ev["Su"], ev["Sv"])
    N /= np.linalg.norm(N, axis=1)[:, None]
    return Projection(face, s, t, leaf, u, v, ev["S"], ev["Su"], ev["Sv"], N, X - ev["S"],
                      np.ones(len(X), dtype=bool))


# ---------------------------------------------------------------------------
# The fit
# ---------------------------------------------------------------------------
def fit(shape, cloud, options=None, region=None, photometry=None, callback=None, **kw):
    """
    Fit `shape` (in place) to `cloud`, globally or inside `region`.

    Parameters
    ----------
    shape : BezierShape
        Model to update. Its current state is the reference of the regularisation.
    cloud : PointCloud
        Measured points with covariances.
    options : FitOptions, optional
        Settings; keywords override individual fields (e.g. continuity="G1").
    region : leaves, optional
        Leaves allowed to change (indices, keys or mask); everything else stays fixed.
    photometry : PhotometricData, optional
        Reflectance observations: fit geometry and albedo jointly.
    callback : callable, optional
        Called as callback(record, shape) after every iteration (e.g. to save the
        control points for a movie of the convergence).

    Returns
    -------
    FitResult
    """
    opts = replace(options or FitOptions(), **kw)
    if opts.continuity not in ("C0", "G1"):
        raise ValueError("continuity must be 'C0' or 'G1'")
    if photometry is not None and opts.geometry_first:
        # stage 1: geometry only; stage 2: geometry + photometry from the stage-1 shape
        if opts.verbose:
            print("  stage 1: geometry")
        geo = fit(shape, cloud, opts, region=region, callback=callback)
        if opts.verbose:
            print("  stage 2: geometry + photometry")
        res = fit(shape, cloud, replace(opts, geometry_first=False, init="project"), region=region,
                  photometry=photometry, callback=callback)
        res.selected = len(geo.history) + (res.selected or len(res.history))
        res.history = ([dict(h, stage=1) for h in geo.history]
                       + [dict(h, stage=2) for h in res.history])
        return res
    X, Sig, Sinv = cloud.points, cloud.cov, cloud.info
    N = len(X)
    log = print if opts.verbose else (lambda *a, **k: None)

    # --- unknowns: free masters of the C0 basis -------------------------------------
    basis = shape.c0_basis()
    nm = basis.n_master
    active = np.zeros(shape.n_leaves, dtype=bool)
    active[shape.leaf_index(region)] = True
    free = basis.free_masters(active)
    if not free.any():
        raise ValueError("no control point is free in this region: enlarge it")
    if region is None:
        shape.make_c0()  # exact C0 start (the reference interpolation is C0 to round-off)
    use_albedo = photometry is not None
    Z3 = sp.kron(basis.Z, sp.identity(3), format="csr")
    ZY = sp.block_diag((Z3, basis.Z), format="csr") if use_albedo else Z3
    free_y = np.concatenate([np.repeat(free, 3), free]) if use_albedo else np.repeat(free, 3)
    Fi, Xi = np.flatnonzero(free_y), np.flatnonzero(~free_y)

    # G1 rows in the master variables, kept where they touch a free master
    Gf = Gx = None
    if opts.continuity == "G1":
        Gz = (shape.g1_matrix() @ basis.Z).tocsr()
        Gz = Gz[np.flatnonzero(abs(Gz) @ free.astype(float) > 0)]
        G3 = sp.kron(Gz, sp.identity(3), format="csr")
        if use_albedo:
            G3 = sp.hstack([G3, sp.csr_matrix((G3.shape[0], nm))], format="csr")
        Gf, Gx = G3[:, Fi], G3[:, Xi]
    Kc = None  # C0: bending across patch edges (per coordinate), scaled by lambda below
    if opts.continuity == "C0" and opts.crease > 0 and opts.smoothing > 0:
        Kc = opts.crease * sp.kron(_crease_matrix(shape), sp.identity(3), format="csr")
        if use_albedo:
            Kc = sp.block_diag((Kc, sp.csr_matrix((shape.n_cp, shape.n_cp))), format="csr")

    # --- current state and reference --------------------------------------------------
    x_ref = shape.get_cp().ravel()
    y = shape.get_cp()[basis.rep].ravel()
    if use_albedo:
        if shape.albedo is None:
            # constant start value: median I / R on the reference shape
            pp = project(shape, photometry.points)
            n = shape.normals(pp.leaf, pp.u, pp.v)
            mu0 = np.einsum("ij,ij->i", n, photometry.sun)
            mu = np.einsum("ij,ij->i", n, photometry.observer)
            ok = (mu0 > 0.2) & (mu > 0.2)
            R, _, _ = photometry.model(mu0[ok], mu[ok], photometry.phase[ok])
            shape.init_albedo(np.median(photometry.reflectance[ok] / R))
        a_ref = shape.get_albedo()
        y = np.concatenate([y, a_ref[basis.rep]])

    # --- start parameterisation -------------------------------------------------------
    radial = opts.init == "radial" or (opts.init == "auto" and shape.is_prior and region is None)
    proj = _initial_projection(shape, X) if radial else project(shape, X, metric=Sinv)
    sig2 = cloud.sigma_iso ** 2
    sub = None  # local fit: follow only the points that can reach the region
    if region is not None:
        near = np.zeros(shape.n_leaves, dtype=bool)
        near[shape.neighbours(np.flatnonzero(active), ring=1)] = True
        sub = np.flatnonzero(near[proj.leaf])
        X, Sig, Sinv, sig2 = X[sub], Sig[sub], Sinv[sub], sig2[sub]
        proj = proj.subset(sub)
        N = len(sub)
    rob = np.ones(N)
    history = []
    system = None
    prev = None
    best, worse = None, 0  # best settled iterate (safeguard against slow divergence)
    lam_g1 = None  # G1 multipliers, warm start of the next solve

    for it in range(opts.iterations):
        t_start = time.perf_counter()
        point_to_point = radial and it == 0
        used = active[proj.leaf] & proj.inside
        idx = np.flatnonzero(used)
        n = proj.normal[idx]
        sn2 = np.einsum("ki,kij,kj->k", n, Sig[idx], n)
        z = np.einsum("ij,ij->i", n, proj.residual[idx]) / np.sqrt(sn2)
        if opts.robust and not point_to_point:
            rob[idx] = _robust_weights(z, opts.robust, opts.robust_k)
        if point_to_point:
            W = Sinv[idx].copy()
        else:
            W = n[:, :, None] * n[:, None, :] / sn2[:, None, None] + opts.damping * Sinv[idx]
        W *= rob[idx, None, None]

        asm = _Assembly(shape, albedo=use_albedo)
        _add_points(asm, shape, proj.leaf[idx], proj.u[idx], proj.v[idx], W, X[idx])

        # regularisation, scaled by the data information per unit face area (stored on
        # the shape by its first fit and reused afterwards: module notes)
        if shape.info_density is None:
            has_data = np.bincount(proj.leaf[idx], minlength=shape.n_leaves) > 0
            area = max(np.sum(shape.leaf_h[has_data] ** 2), 1e-12)
            shape.info_density = float(np.sum(rob[idx] / sig2[idx]) / area)
        w_bar = shape.info_density
        leaves = np.flatnonzero(active)
        l_c = opts.smoothing
        if opts.smoothing_start and opts.smoothing_start > opts.smoothing:
            l_c = max(opts.smoothing, opts.smoothing_start * 0.5**it)  # continuation
        _add_regularisation(asm, shape, leaves, w_bar * l_c**4, opts.ridge * w_bar, x_ref)

        photo_stats = {}
        if use_albedo:
            pp = project(shape, photometry.points)
            terms = photometric_terms(shape, photometry, pp.leaf, pp.u, pp.v)
            pidx = np.flatnonzero(terms["valid"] & active[pp.leaf] & pp.inside)
            pres = (photometry.reflectance[pidx] - terms["pred"][pidx]) / photometry.sigma[pidx]
            pw = (_robust_weights(pres, "huber", opts.photo_robust_k) if opts.photo_robust_k
                  else np.ones(len(pidx)))
            _add_photometry(asm, shape, photometry, pidx, pp, terms, shape.get_cp().ravel(),
                            shape.get_albedo(), pw, opts.photo_damping)
            photo_stats = {"rms_photo": float(np.sqrt(np.mean(pres**2))), "n_photo": len(pidx)}
            pa = np.bincount(pp.leaf[pidx], minlength=shape.n_leaves) > 0
            w_a = np.sum((terms["R"][pidx] / photometry.sigma[pidx]) ** 2) / max(
                np.sum(shape.leaf_h[pa] ** 2), 1e-12)
            _add_regularisation(asm, shape, leaves, w_a * opts.albedo_smoothing**4,
                                opts.albedo_ridge * w_a, a_ref, scalar=True)

        # reduce to the masters, move the fixed ones to the right-hand side, solve
        H, g = asm.matrices()
        if Kc is not None:
            ref = np.concatenate([x_ref, a_ref]) if use_albedo else x_ref
            H = H + (w_bar * l_c**4) * Kc
            g = g + (w_bar * l_c**4) * (Kc @ ref)
        Hr = (ZY.T @ H @ ZY).tocsr()
        gr = ZY.T @ g
        A = Hr[Fi][:, Fi]
        b = gr[Fi] - Hr[Fi][:, Xi] @ y[Xi]
        d = None if Gf is None else -(Gx @ y[Xi])
        t_sol = t_sol_start = time.perf_counter()
        yF, info = solve_constrained(A, b, Gf, d, lam0=lam_g1)
        t_sol = time.perf_counter() - t_sol
        lam_g1 = info.get("multipliers")
        y[Fi] = yF
        x = ZY @ y
        shape.set_cp(x[:3 * shape.n_cp])
        if use_albedo:
            shape.set_albedo(x[3 * shape.n_cp:])
        system = {"solver": info["solver"], "ZF": ZY[:, Fi], "albedo": use_albedo}

        # new foot points and statistics; on a closed body, once the continuation has
        # settled, the surface moves little and the previous foot points start the
        # projection. Not on an open surface: a foot point clamped to the border would
        # stay there (fresh k-d tree seeds instead).
        settled_now = l_c <= opts.smoothing and not point_to_point
        warm = (proj.face, proj.s, proj.t) if shape.closed and settled_now else None
        t_prj = time.perf_counter()
        proj = project(shape, X, metric=Sinv, init=warm)
        t_prj = time.perf_counter() - t_prj
        used = active[proj.leaf] & proj.inside
        idx = np.flatnonzero(used)
        n = proj.normal[idx]
        sn2 = np.einsum("ki,kij,kj->k", n, Sig[idx], n)
        dist = np.einsum("ij,ij->i", n, proj.residual[idx])
        z = dist / np.sqrt(sn2)
        rec = {"it": it + 1, "rms_z": float(np.sqrt(np.mean(z**2))),
               "rms_d": float(np.sqrt(np.mean(dist**2))), "n": int(len(idx)),
               "g1_violation": float(info["violation"]), "al_iterations": info["iterations"],
               "seconds": time.perf_counter() - t_start,
               # wall-time split: weights + point blocks + regularisation, the sparse
               # factorisation and constrained solve, the projection of the points
               "t_assemble": t_sol_start - t_start, "t_solve": t_sol, "t_project": t_prj,
               "unknowns": int(len(Fi)), "factor_nnz": info["solver"].factor_nnz,
               **photo_stats}
        history.append(rec)
        if callback is not None:
            callback(rec, shape)
        log(f"  it {rec['it']:2d}: normalised RMS {rec['rms_z']:.4f}, distance RMS {rec['rms_d']:.4g}, "
            f"{rec['n']} pts" + (f", photo RMS {rec['rms_photo']:.3f}" if photo_stats else "")
            + f"  ({rec['seconds']:.2f} s)")
        cur = rec["rms_z"] + rec.get("rms_photo", 0.0)
        settled = l_c <= opts.smoothing and not point_to_point  # continuation finished
        if settled:
            if best is None or cur < best["merit"]:
                best = {"merit": cur, "it": it + 1, "cp": shape.get_cp(), "proj": proj, "idx": idx,
                        "z": z, "system": system,
                        "albedo": shape.get_albedo() if use_albedo else None}
                worse = 0
            else:
                worse += 1
                if worse >= 2:  # two iterations without improvement: stop
                    break
            if prev is not None and abs(prev - cur) <= opts.tol * cur:
                break
        prev = cur

    # return the best settled iterate (the last one unless the residual started to grow)
    selected = len(history)
    if best is not None and best["it"] < len(history):
        shape.set_cp(best["cp"])
        if use_albedo:
            shape.set_albedo(best["albedo"])
        proj, idx, z, system = best["proj"], best["idx"], best["z"], best["system"]
        selected = best["it"]
        log(f"  kept iteration {selected} (lowest normalised RMS)")
    shape.is_prior = False
    if sub is not None:  # local fit: statistics of the whole cloud on the returned shape
        X, Sig, Sinv = cloud.points, cloud.cov, cloud.info
        N = len(X)
        rob_sub, rob = rob, np.ones(N)
        rob[sub] = rob_sub
        proj = project(shape, X, metric=Sinv)
        idx = np.flatnonzero(active[proj.leaf] & proj.inside)
        n = proj.normal[idx]
        sn2 = np.einsum("ki,kij,kj->k", n, Sig[idx], n)
        z = np.einsum("ij,ij->i", n, proj.residual[idx]) / np.sqrt(sn2)
    zall = np.full(N, np.nan)
    zall[idx] = z
    if opts.robust:
        rob[idx] = _robust_weights(z, opts.robust, opts.robust_k)
    count = np.bincount(proj.leaf[idx], minlength=shape.n_leaves)
    ss = np.bincount(proj.leaf[idx], weights=z**2, minlength=shape.n_leaves)
    with np.errstate(invalid="ignore", divide="ignore"):
        leaf_rms = np.sqrt(ss / count)
    photo = None
    if use_albedo:  # predicted reflectance on the returned shape
        pp = project(shape, photometry.points)
        terms = photometric_terms(shape, photometry, pp.leaf, pp.u, pp.v)
        photo = {"projection": pp, "valid": terms["valid"], "pred": terms["pred"]}
    used = np.zeros(N, dtype=bool)
    used[idx] = True
    return FitResult(history, proj, used, zall, rob, leaf_rms, count, system, opts, photo, selected)


# ---------------------------------------------------------------------------
# Diagnostics, adaptivity, uncertainty
# ---------------------------------------------------------------------------
def residual_stats(shape, cloud):
    """
    Normalised normal residuals of a cloud against the current shape.

    Returns (z (N,), leaf_rms (n_leaves,), leaf_count (n_leaves,), projection).
    """
    proj = project(shape, cloud.points, metric=cloud.info)
    n = proj.normal
    sn2 = np.einsum("ki,kij,kj->k", n, cloud.cov, n)
    z = np.einsum("ij,ij->i", n, proj.residual) / np.sqrt(sn2)
    z[~proj.inside] = np.nan
    ok = proj.inside
    count = np.bincount(proj.leaf[ok], minlength=shape.n_leaves)
    ss = np.bincount(proj.leaf[ok], weights=z[ok] ** 2, minlength=shape.n_leaves)
    with np.errstate(invalid="ignore", divide="ignore"):
        rms = np.sqrt(ss / count)
    return z, rms, count, proj


def adapt(shape, cloud, threshold=1.5, max_level=3, rounds=3, mode="h", min_points=2.0,
          options=None, **kw):
    """
    Residual-driven local hp-refinement.

    Fit once, then repeatedly refine the leaves whose normalised residual RMS exceeds
    `threshold` (mode "h": split them; mode "p": raise their degree by one), provided
    they hold at least `min_points` times as many points as control points, and re-fit
    locally around them. Returns the last FitResult and the keys of the leaves that
    were created or elevated (those of the final layout).
    """
    start = {tuple(k) for k in shape.keys.tolist()}
    start_deg = dict(zip(map(tuple, shape.keys.tolist()), shape.degree.tolist()))
    res = fit(shape, cloud, options, **kw)
    for _ in range(rounds):
        _, rms, count, _ = residual_stats(shape, cloud)
        nb = (shape.degree + 1) ** 2
        bad = (rms > threshold) & (count >= min_points * nb * (4 if mode == "h" else 1))
        if mode == "h":
            bad &= shape.keys[:, 1] < max_level
        if not bad.any():
            break
        new = shape.refine(bad) if mode == "h" else shape.elevate(bad)
        region = shape.neighbours(shape.leaf_index(new), ring=1)
        res = fit(shape, cloud, options, region=region, **kw)
    changed = [tuple(k) for k, p in zip(shape.keys.tolist(), shape.degree.tolist())
               if tuple(k) not in start or start_deg[tuple(k)] != p]
    return res, changed


def normal_sigma(shape, result, leaf, u, v, batch=128):
    """
    Formal 1-sigma uncertainty of the surface along its normal at (leaf, u, v).

    Uses the factorised normal equations of the last iteration of `result`: the
    posterior covariance of the free masters is K^-1 (exact for C0; the limit of the
    augmented-Lagrangian matrix for G1). Points on leaves that were held fixed
    (outside the region of a local fit) get 0.
    """
    sysm = result.system
    leaf = np.asarray(leaf)
    ev = shape.evaluate(leaf, u, v, order=1)
    n = np.cross(ev["Su"], ev["Sv"])
    n /= np.linalg.norm(n, axis=1)[:, None]
    ZF = sysm["ZF"].tocsc()
    out = np.empty(len(leaf))
    rows_all, cols_all, vals_all = [], [], []
    for p in np.unique(shape.degree[leaf]):
        sel = np.flatnonzero(shape.degree[leaf] == p)
        B = bz.tensor_basis(int(p), u[sel], v[sel])["B"]
        nb = B.shape[1]
        base = 3 * shape.offset[leaf[sel]]
        # sensitivity of n . S to control point a, coordinate c: B_a n_c at row 3 (o + a) + c
        r = (base[:, None, None] + 3 * np.arange(nb)[None, :, None] + np.arange(3)[None, None, :])
        vals = B[:, :, None] * n[sel][:, None, :]
        rows_all.append(r.reshape(len(sel), -1))
        vals_all.append(vals.reshape(len(sel), -1))
        cols_all.append(np.repeat(sel, 3 * nb).reshape(len(sel), -1))
    Q = sp.csc_matrix((np.concatenate([v.ravel() for v in vals_all]),
                       (np.concatenate([r.ravel() for r in rows_all]),
                        np.concatenate([c.ravel() for c in cols_all]))),
                      shape=(ZF.shape[0], len(leaf)))
    Qr = (ZF.T @ Q).tocsc()
    for c0 in range(0, len(leaf), batch):
        q = Qr[:, c0:c0 + batch].toarray()
        sol = sysm["solver"].solve(q)
        out[c0:c0 + batch] = np.sqrt(np.maximum(np.sum(q * sol, axis=0), 0.0))
    return out
