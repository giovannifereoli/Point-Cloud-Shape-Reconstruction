"""
Gravity and surface slopes of a fitted body.

The Bézier surface is tessellated into a closed triangle mesh and its constant-
density gravity is computed with the polyhedron formulation of Werner and Scheeres
(1997):

    g(p) = -G rho sum_edges E_e r_e L_e  +  G rho sum_faces F_f r_f omega_f

with E_e = n_A n_A,e^T + n_B n_B,e^T (face normals times outward edge normals of the
two faces of edge e), F_f = n_f n_f^T, L_e = ln((a + b + e) / (a + b - e)) the edge
potential factor and omega_f the solid angle of face f seen from p.

The slope at a surface point is the angle between the outward normal and the
opposite of the effective acceleration (gravity plus centrifugal, for a uniform
rotation about the z axis of the body frame through the centre of mass).
"""

import numpy as np

__all__ = ["G", "polyhedron_gravity", "surface_slopes"]

G = 6.67430e-11  # gravitational constant [m^3 kg^-1 s^-2]


def _edges(V, F):
    """Unique edges with their two faces and the outward in-plane edge normals."""
    tri = V[F]
    nf = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    nf /= np.linalg.norm(nf, axis=1)[:, None]
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])  # directed, per face
    face = np.tile(np.arange(len(F)), 3)
    d = V[e[:, 1]] - V[e[:, 0]]
    ne = np.cross(d, nf[face])  # points out of the face, in its plane
    ne /= np.linalg.norm(ne, axis=1)[:, None]
    key = np.sort(e, axis=1)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    if np.any(cnt != 2):
        raise ValueError("mesh is not closed (every edge must have two faces)")
    order = np.argsort(inv, kind="stable")
    first, second = order[0::2], order[1::2]
    Ee = (nf[face[first]][:, :, None] * ne[first][:, None, :]
          + nf[face[second]][:, :, None] * ne[second][:, None, :])
    return e[first], Ee, nf


def polyhedron_gravity(V, F, points, density, chunk=64):
    """
    Gravitational acceleration of a constant-density closed polyhedron.

    Parameters
    ----------
    V, F : ndarray
        Vertices [m] and outward-oriented triangles.
    points : ndarray (m, 3)
        Field points [m] (outside, on, or inside the body).
    density : float
        [kg m^-3].

    Returns
    -------
    ndarray (m, 3)
        Acceleration [m s^-2].
    """
    V = np.asarray(V, dtype=float)
    F = np.asarray(F, dtype=np.int64)
    points = np.asarray(points, dtype=float)
    edges, Ee, nf = _edges(V, F)
    Ff = nf[:, :, None] * nf[:, None, :]
    # E_e (v_e - p) and F_f (v_f - p) are affine in p: sum_e L_e E_e (v_e - p) =
    # L @ (E v) - (L @ E) p, so only the scalar factors L_e, omega_f are needed per pair
    V0, V1 = V[edges[:, 0]], V[edges[:, 1]]
    el = np.linalg.norm(V1 - V0, axis=1)
    Ev = np.einsum("eij,ej->ei", Ee, V0)
    Fv = np.einsum("fij,fj->fi", Ff, V[F[:, 0]])
    Ee9, Ff9 = Ee.reshape(-1, 9), Ff.reshape(-1, 9)
    T = V[F]  # (n_f, 3, 3)
    out = np.empty((len(points), 3))
    for c0 in range(0, len(points), chunk):
        p = points[c0:c0 + chunk]
        # edges: L_e = ln((a + b + e) / (a + b - e))
        a = np.linalg.norm(V0[None] - p[:, None], axis=2)
        b = np.linalg.norm(V1[None] - p[:, None], axis=2)
        Le = np.log((a + b + el) / np.maximum(a + b - el, 1e-300))
        ge = Le @ Ev - np.einsum("pij,pj->pi", (Le @ Ee9).reshape(-1, 3, 3), p)
        # faces: solid angle omega_f (van Oosterom-Strackee)
        q1, q2, q3 = (T[None, :, k] - p[:, None] for k in range(3))
        n1, n2, n3 = (np.linalg.norm(q, axis=2) for q in (q1, q2, q3))
        num = np.einsum("pfi,pfi->pf", q1, np.cross(q2, q3))
        den = (n1 * n2 * n3 + n1 * np.einsum("pfi,pfi->pf", q2, q3)
               + n2 * np.einsum("pfi,pfi->pf", q3, q1) + n3 * np.einsum("pfi,pfi->pf", q1, q2))
        om = 2.0 * np.arctan2(num, den)
        gf = om @ Fv - np.einsum("pij,pj->pi", (om @ Ff9).reshape(-1, 3, 3), p)
        out[c0:c0 + chunk] = G * density * (-ge + gf)
    return out


def surface_slopes(shape, density, period_hours=None, m=None, length_unit=1.0, spin_axis=(0, 0, 1)):
    """
    Slopes of a closed `BezierShape` at the centres of its tessellation triangles.

    Parameters
    ----------
    shape : BezierShape
    density : float
        Bulk density [kg m^-3].
    period_hours : float, optional
        Rotation period (None: no rotation).
    m : int, optional
        Tessellation resolution (see BezierShape.tessellate).
    length_unit : float
        Metres per model length unit (1000 for a model in km).
    spin_axis : array_like
        Rotation axis in the body frame (through the centre of mass).

    Returns
    -------
    dict with 'V', 'F' (mesh, model units), 'centres', 'normals', 'acc' (m s^-2),
    'slope' (deg) per triangle, and 'mass' (kg).
    """
    V, F = shape.tessellate(m)
    Vm = V * length_unit
    tri = Vm[F]
    c = tri.mean(axis=1)
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    nrm /= np.linalg.norm(nrm, axis=1)[:, None]
    vol = np.einsum("ij,ij->", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])) / 6.0
    v6 = np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2]))
    com = (v6[:, None] * tri.sum(axis=1)).sum(axis=0) / (4.0 * v6.sum())
    acc = polyhedron_gravity(Vm, F, c, density)
    if period_hours:
        w = 2.0 * np.pi / (period_hours * 3600.0)
        k = np.asarray(spin_axis, float) / np.linalg.norm(spin_axis)
        r = c - com
        acc += w**2 * (r - (r @ k)[:, None] * k)  # centrifugal, about the spin axis
    cosang = -np.einsum("ij,ij->i", nrm, acc) / np.linalg.norm(acc, axis=1)
    slope = np.degrees(np.arccos(np.clip(cosang, -1.0, 1.0)))
    return {"V": V, "F": F, "centres": c / length_unit, "normals": nrm, "acc": acc,
            "slope": slope, "mass": density * vol}
