"""
Photometry: reflectance models, photometric observations, and their linearisation.

An observation k is a reflectance (I/F) measured at a surface location x_k under
a known illumination direction s_k (towards the Sun) and viewing direction o_k
(towards the camera). The model is

    I_k = A(x_k) R(mu0_k, mu_k, alpha_k),   mu0 = n . s,   mu = n . o,   cos alpha = s . o,

with n the outward unit normal of the Bézier surface and A an albedo field stored
on the same patches as the geometry. Both the normal (through the control points)
and the albedo enter, so a joint fit recovers slopes and albedo together
(photoclinometry); with several illumination geometries the slope/albedo
ambiguity of a single image disappears.

Linearisation (used by `fitting.fit`): with N = S_u x S_v and n = N / |N|,

    dn = (I - n n^T) dN / |N|,   dN = dS_u x S_v + S_u x dS_v,

so for a displacement d of control point P_a with basis derivatives (Bu_a, Bv_a)

    dI = Bu_a d . (S_v x w) + Bv_a d . (w x S_u),   w = A (I - n n^T)(R_mu0 s + R_mu o) / |N|,

and dI / dA_a = B_a R for the albedo control values.
"""

from dataclasses import dataclass, field

import numpy as np

from . import bernstein as bz

__all__ = [
    "Lambert",
    "LommelSeeliger",
    "LunarLambert",
    "PhotometricData",
    "photometric_terms",
]


class Lambert:
    """R = mu0 (an ideal diffuser)."""

    name = "Lambert"

    def __call__(self, mu0, mu, alpha):
        one = np.ones_like(mu0)
        return mu0, one, 0.0 * one


class LommelSeeliger:
    """R = mu0 / (mu0 + mu) (single scattering, dark surfaces)."""

    name = "Lommel-Seeliger"

    def __call__(self, mu0, mu, alpha):
        d = mu0 + mu
        return mu0 / d, mu / d**2, -mu0 / d**2


class LunarLambert:
    """
    McEwen's lunar-Lambert law R = (1 - L) mu0 + 2 L mu0 / (mu0 + mu).

    L(alpha) blends Lommel-Seeliger (L = 1, low phase) into Lambert (L = 0); by
    default L = exp(-alpha / 60 deg). Pass a constant or a callable of alpha [rad].
    """

    name = "Lunar-Lambert"

    def __init__(self, L=None):
        self.L = L if L is not None else (lambda a: np.exp(-a / np.radians(60.0)))

    def __call__(self, mu0, mu, alpha):
        L = self.L(alpha) if callable(self.L) else self.L * np.ones_like(mu0)
        d = mu0 + mu
        R = (1.0 - L) * mu0 + 2.0 * L * mu0 / d
        return R, (1.0 - L) + 2.0 * L * mu / d**2, -2.0 * L * mu0 / d**2


@dataclass
class PhotometricData:
    """
    Photometric observations.

    Attributes
    ----------
    points : ndarray (N, 3)
        Surface locations (e.g. intersections of pixel rays with the current model).
    sun : ndarray (N, 3)
        Unit vectors from the surface towards the Sun.
    observer : ndarray (N, 3)
        Unit vectors from the surface towards the camera.
    reflectance : ndarray (N,)
        Measured I/F.
    sigma : ndarray (N,)
        1-sigma of the reflectance.
    model : callable
        Reflectance law (Lambert, LommelSeeliger, LunarLambert).
    min_cos : float
        Observations with mu0 or mu below this (grazing, shadowed, hidden) are skipped.
    """

    points: np.ndarray
    sun: np.ndarray
    observer: np.ndarray
    reflectance: np.ndarray
    sigma: np.ndarray
    model: object = field(default_factory=LunarLambert)
    min_cos: float = 0.05

    def __post_init__(self):
        self.points = np.asarray(self.points, dtype=float)
        n = len(self.points)
        unit = lambda a: a / np.linalg.norm(a, axis=1)[:, None]
        self.sun = unit(np.broadcast_to(np.asarray(self.sun, dtype=float), (n, 3)))
        self.observer = unit(np.broadcast_to(np.asarray(self.observer, dtype=float), (n, 3)))
        self.reflectance = np.asarray(self.reflectance, dtype=float)
        self.sigma = np.broadcast_to(np.asarray(self.sigma, dtype=float), (n,)).copy()

    def __len__(self):
        return len(self.points)

    @property
    def phase(self):
        """Phase angle [rad]."""
        return np.arccos(np.clip(np.einsum("ij,ij->i", self.sun, self.observer), -1.0, 1.0))

    def subset(self, mask):
        return PhotometricData(self.points[mask], self.sun[mask], self.observer[mask],
                               self.reflectance[mask], self.sigma[mask], self.model, self.min_cos)


def photometric_terms(shape, data, leaf, u, v):
    """
    Model reflectance and Jacobians of photometric observations at (leaf, u, v).

    Returns a dict with
        'valid' (N,) bool    : lit and visible (mu0, mu > min_cos)
        'pred'  (N,)         : model I/F
        'R'     (N,)         : reflectance law value (dI/dA per unit basis weight)
        'mu0', 'mu' (N,)     : cosines of incidence and emission
        'w_u', 'w_v' (N, 3)  : dI/dP_a = Bu_a w_u + Bv_a w_v (see module docstring)
    `jacobian_rows` turns these into dense Jacobian rows per leaf degree.
    """
    ev = shape.evaluate(leaf, u, v, order=1)
    Su, Sv = ev["Su"], ev["Sv"]
    N = np.cross(Su, Sv)
    nN = np.linalg.norm(N, axis=1)
    n = N / nN[:, None]
    s, o = data.sun, data.observer
    mu0 = np.einsum("ij,ij->i", n, s)
    mu = np.einsum("ij,ij->i", n, o)
    valid = (mu0 > data.min_cos) & (mu > data.min_cos)
    R, R0, R1 = data.model(np.maximum(mu0, 1e-6), np.maximum(mu, 1e-6), data.phase)
    A = shape.evaluate_albedo(leaf, u, v)
    g = A[:, None] * (R0[:, None] * s + R1[:, None] * o)
    w = (g - n * np.einsum("ij,ij->i", n, g)[:, None]) / nN[:, None]  # A (I - n n^T) g / |N|
    return {
        "valid": valid,
        "pred": A * R,
        "R": R,
        "mu0": mu0,
        "mu": mu,
        "w_u": np.cross(Sv, w),  # multiplies Bu_a
        "w_v": np.cross(w, Su),  # multiplies Bv_a
    }


def jacobian_rows(p, u, v, terms, rows):
    """
    Dense Jacobian rows of observations `rows` on degree-p leaves.

    Returns Jg (m, 3 nb) in the interleaved control-point layout (index 3 a + c) and
    Ja (m, nb).
    """
    basis = bz.tensor_basis(p, u, v, order=1)
    Jg = (basis["Bu"][:, :, None] * terms["w_u"][rows][:, None, :]
          + basis["Bv"][:, :, None] * terms["w_v"][rows][:, None, :])
    Ja = basis["B"] * terms["R"][rows][:, None]
    return Jg.reshape(len(rows), -1), Ja
