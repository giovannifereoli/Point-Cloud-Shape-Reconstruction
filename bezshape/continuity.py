"""
Continuity between patches: an exact C0 basis and linear G1 constraints.

Every leaf owns its control points. Continuity is a set of linear relations between
them, generated contact by contact (two leaves touching along a segment, see
`topology.find_contacts`). All relations are exact because they are built from the
exact maps of `bernstein.py`:

C0 (positions)
    On a contact the two boundary curves must coincide. The side of the *finer* (or,
    at equal size, the higher-degree) leaf is the slave; its edge control points are
    a fixed linear combination of the master's,

        e_slave = Elev(p_m -> p_s) Restrict(t0, t1) e_master,

    which covers conforming edges (identity), hanging nodes (restriction to half an
    edge) and mixed degrees (elevation). Eliminating all slaves leaves the master
    control points y, and every control point is x = Z y. Fits in the y variables are
    C0 by construction.

G1 (tangent planes)
    On a contact with inward cross-boundary derivatives D_A, D_B (one per side) and
    edge derivative E' (all per unit of lattice length), the patches join with a
    continuous tangent plane if

        D_A(t) + D_B(t) + alpha(t) E'(t) = 0     for all t on the contact.

    alpha = 0 is parametric C1 (regular vertices, faces unfolded flat); along a cube
    edge leaving an extraordinary vertex of valence n (the 8 cube corners, n = 3)
    alpha falls linearly from alpha0 = -2 cos(2 pi / n) at that vertex to 0 one
    root-patch length away. alpha depends on the position along the edge only (see
    `topology.Contact`), so h-refinement of a G1 model keeps every row satisfied and
    a local re-fit with fixed surroundings stays feasible. The identity is polynomial
    of degree q = max(p_A, p_B); its q + 1 Bernstein coefficients give q + 1 linear
    rows per coordinate. The rows are homogeneous and may be redundant (e.g. around
    a vertex); the solver tolerates that.
"""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from . import bernstein as bz
from .topology import side_indices

__all__ = ["C0Basis", "c0_basis", "g1_matrix", "continuity_defects", "side_param_to_uv"]


@dataclass
class C0Basis:
    """
    Exact C0 parameterisation x = Z y of all control points by master points y.

    Attributes
    ----------
    Z : scipy.sparse.csr_matrix (n_cp, n_master)
        Expansion matrix (applied to each coordinate).
    rep : ndarray (n_master,)
        For every master, one control point equal to it (to read y from x).
    leaf_of_cp : ndarray (n_cp,)
        Leaf of every control point.
    """

    Z: sp.csr_matrix
    rep: np.ndarray
    leaf_of_cp: np.ndarray

    @property
    def n_master(self):
        return self.Z.shape[1]

    def free_masters(self, active):
        """
        Masters that influence only active leaves (boolean mask over leaves).

        These are the unknowns of a local fit: moving them changes no inactive leaf.
        """
        Zc = self.Z.tocoo()
        outside = ~active[self.leaf_of_cp[Zc.row]]
        count = np.bincount(Zc.col, weights=outside.astype(float), minlength=self.n_master)
        return count == 0


def _slave_master(c, degree):
    """Order a contact as (slave, master): finer side, then higher degree, then B."""
    a = (c.leaf_a, c.side_a, c.ta0, c.ta1, c.size_a)
    b = (c.leaf_b, c.side_b, c.tb0, c.tb1, c.size_b)
    if c.size_a < c.size_b or (c.size_a == c.size_b and degree[c.leaf_a] > degree[c.leaf_b]):
        return a, b
    return b, a


def c0_basis(shape):
    """Build the exact C0 basis of a `BezierShape` (see module docstring)."""
    deg, off = shape.degree, shape.offset
    n_cp = shape.n_cp
    parent = np.arange(n_cp)

    def find(i):  # union-find with path halving
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    relations = []  # (slave cp, master cps, weights): a non-trivial linear combination
    for c in shape.contacts():
        (ls, ss, s0, s1, _), (lm, sm, m0, m1, _) = _slave_master(c, deg)
        ps, pm = int(deg[ls]), int(deg[lm])
        if ps < pm:
            raise ValueError("finer leaf has a lower degree than its coarse neighbour; "
                             "call shape._fix_degree_conflicts()")
        M = bz.restriction_matrix(pm, m0, m1, ps)  # master edge -> contact (canonical order)
        perm = np.argmax(bz.restriction_matrix(ps, s0, s1), axis=1)  # identity or reversal
        srow = off[ls] + side_indices(ps, ss)[0]
        mrow = off[lm] + side_indices(pm, sm)[0]
        for k in range(ps + 1):
            w = M[k]
            nz = np.flatnonzero(np.abs(w) > 1e-13)
            s_cp = srow[perm[k]]
            if len(nz) == 1 and abs(w[nz[0]] - 1.0) < 1e-12:
                a, b = find(s_cp), find(mrow[nz[0]])  # plain equality: merge the classes
                if a != b:
                    parent[max(a, b)] = min(a, b)
            else:
                relations.append((s_cp, mrow[nz], w[nz]))

    root = np.array([find(i) for i in range(n_cp)])

    # Slave classes: one definition each (duplicates from both halves of a hanging
    # edge describe the same point and agree)
    defs = {}
    for s_cp, m_cps, w in relations:
        r = root[s_cp]
        if r not in defs:
            defs[r] = (root[m_cps], w)

    memo, visiting = {}, set()

    def expand(r):  # class -> {master class: weight}, resolving chains of slaves
        if r not in defs:
            return {r: 1.0}
        if r in memo:
            return memo[r]
        if r in visiting:
            raise RuntimeError("cyclic continuity relations")
        visiting.add(r)
        acc = defaultdict(float)
        for m, w in zip(*defs[r]):
            for mm, ww in expand(m).items():
                acc[mm] += w * ww
        visiting.discard(r)
        memo[r] = dict(acc)
        return memo[r]

    is_master_cp = np.array([root[i] not in defs for i in range(n_cp)])
    masters, rep = np.unique(root[is_master_cp], return_index=True)
    rep = np.flatnonzero(is_master_cp)[rep]
    col = {int(m): k for k, m in enumerate(masters)}

    rows, cols, vals = [], [], []
    mcp = np.flatnonzero(is_master_cp)
    rows.append(mcp)
    cols.append(np.array([col[int(r)] for r in root[mcp]], dtype=np.int64))
    vals.append(np.ones(len(mcp)))
    for i in np.flatnonzero(~is_master_cp):
        e = expand(root[i])
        ks = [col[int(m)] for m, w in e.items() if abs(w) > 1e-15]
        ws = [w for w in e.values() if abs(w) > 1e-15]
        rows.append(np.full(len(ks), i))
        cols.append(np.array(ks, dtype=np.int64))
        vals.append(np.array(ws))
    Z = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(n_cp, len(masters)))
    return C0Basis(Z, rep, shape.cp_leaf())


def g1_matrix(shape):
    """
    Linear G1 constraint rows C (n_rows, n_cp) such that C x = 0 per coordinate.

    Rows are normalised to unit 2-norm. Use with the C0 basis: C Z y = 0.
    """
    deg, off = shape.degree, shape.offset
    rows, cols, vals = [], [], []
    r = 0
    for c in shape.contacts():
        pa, pb = int(deg[c.leaf_a]), int(deg[c.leaf_b])
        q = max(pa, pb)
        a0, a1 = (off[c.leaf_a] + i for i in side_indices(pa, c.side_a))
        b0, b1 = (off[c.leaf_b] + i for i in side_indices(pb, c.side_b))
        RA = bz.restriction_matrix(pa, c.ta0, c.ta1, q)  # side of A -> contact, degree q
        RB = bz.restriction_matrix(pb, c.tb0, c.tb1, q)
        fa, fb = pa / c.size_a, pb / c.size_b  # cross derivatives per lattice unit

        # alpha(t) E'(t) / L: E = RA @ x[a0] (degree q on the contact), alpha linear in t
        # from alpha_start to alpha_end (signed; nonzero near cube corners only)
        al_s, al_e = c.alpha_start, c.alpha_end
        Dal = np.zeros((q + 1, q + 1))
        if al_s or al_e:
            for j in range(q + 1):
                if j < q:  # alpha_s (1 - t) E'(t): coefficient (q - j)(E_{j+1} - E_j)
                    Dal[j, j + 1] += al_s * (q - j)
                    Dal[j, j] -= al_s * (q - j)
                if j > 0:  # alpha_e t E'(t): coefficient j (E_j - E_{j-1})
                    Dal[j, j] += al_e * j
                    Dal[j, j - 1] -= al_e * j
            Dal /= c.length

        cA0 = -fa * RA + Dal @ RA
        cA1 = fa * RA
        cB0 = -fb * RB
        cB1 = fb * RB
        idx = np.concatenate([a0, a1, b0, b1])
        coef = np.hstack([cA0, cA1, cB0, cB1])  # (q+1, 2(pa+1) + 2(pb+1))
        coef /= np.maximum(np.linalg.norm(coef, axis=1), 1e-300)[:, None]
        for j in range(q + 1):
            rows.append(np.full(len(idx), r))
            cols.append(idx)
            vals.append(coef[j])
            r += 1
    if r == 0:
        return sp.csr_matrix((0, shape.n_cp))
    C = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(r, shape.n_cp))
    C.sum_duplicates()
    return C


def side_param_to_uv(side, t):
    """Local (u, v) of side parameter t on a side (natural direction)."""
    t = np.asarray(t, dtype=float)
    one, zero = np.ones_like(t), np.zeros_like(t)
    return {0: (t, zero), 1: (one, t), 2: (t, one), 3: (zero, t)}[side]


def continuity_defects(shape, n=9, exclude_corners=True):
    """
    Position gaps and normal-angle jumps across every contact, sampled at n points.

    Returns a dict with 'gap' (length units) and 'angle' (degrees), one value per
    sample. With exclude_corners the two end samples of each contact are dropped
    (at an extraordinary vertex the normal is a limit and the jump is not defined).
    """
    tau = np.linspace(0.0, 1.0, n)
    if exclude_corners:
        tau = tau[1:-1]
    la, ua, va, lb, ub, vb = [], [], [], [], [], []
    for c in shape.contacts():
        u, v = side_param_to_uv(c.side_a, c.ta0 + (c.ta1 - c.ta0) * tau)
        la.append(np.full(len(tau), c.leaf_a)); ua.append(u); va.append(v)
        u, v = side_param_to_uv(c.side_b, c.tb0 + (c.tb1 - c.tb0) * tau)
        lb.append(np.full(len(tau), c.leaf_b)); ub.append(u); vb.append(v)
    A = shape.evaluate(np.concatenate(la), np.concatenate(ua), np.concatenate(va), 1)
    B = shape.evaluate(np.concatenate(lb), np.concatenate(ub), np.concatenate(vb), 1)
    gap = np.linalg.norm(A["S"] - B["S"], axis=1)
    nA, nB = np.cross(A["Su"], A["Sv"]), np.cross(B["Su"], B["Sv"])
    nA /= np.linalg.norm(nA, axis=1)[:, None]
    nB /= np.linalg.norm(nB, axis=1)[:, None]
    # angle via atan2 of |cross| and dot: accurate also for tiny angles
    ang = np.degrees(np.arctan2(np.linalg.norm(np.cross(nA, nB), axis=1),
                                np.einsum("ij,ij->i", nA, nB)))
    return {"gap": gap, "angle": ang}
