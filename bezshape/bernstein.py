"""
Bernstein polynomials and the linear maps between Bézier coefficient vectors.

Everything in the package is built on four exact, linear operations on the
control points of a degree-p Bézier curve c(t) = sum_i c_i B^p_i(t), t in [0, 1]:

- evaluation of the basis and of its derivatives          (`bernstein`)
- restriction to a sub-interval [a, b] (de Casteljau)      (`restriction_matrix`)
- degree elevation p -> q                                  (`elevation_matrix`)
- exact integrals of products of basis derivatives         (`gram_matrices`)

A tensor-product patch S(u, v) = sum_ij P_ij B^p_i(u) B^p_j(v) applies the 1-D
maps along each direction. Control points of a patch are stored as an array
(p+1, p+1, 3) indexed [i, j] with i along u and j along v; the flattened local
index of P_ij is a = i * (p+1) + j.
"""

from functools import lru_cache
from math import comb

import numpy as np

__all__ = [
    "bernstein",
    "tensor_basis",
    "elevation_matrix",
    "restriction_matrix",
    "gram_matrices",
    "thin_plate_matrix",
    "mass_matrix",
    "lobatto_nodes",
    "interpolation_matrix",
]


def _binomials(n):
    """Row n of Pascal's triangle as floats."""
    return np.array([comb(n, k) for k in range(n + 1)], dtype=float)


def bernstein(p, t, nu=0):
    """
    Bernstein basis of degree p, or its nu-th derivative, at the parameters t.

    Parameters
    ----------
    p : int
        Polynomial degree.
    t : array_like, shape (m,)
        Parameters (normally in [0, 1]; values outside extrapolate).
    nu : int
        Derivative order (0 = values).

    Returns
    -------
    ndarray, shape (m, p+1)
        Column i holds d^nu/dt^nu B^p_i(t).
    """
    t = np.atleast_1d(np.asarray(t, dtype=float))
    m = t.shape[0]
    q = p - nu
    if q < 0:
        return np.zeros((m, p + 1))
    # Lower-degree basis B^{q}_k(t) = C(q,k) t^k (1-t)^(q-k), with the powers built by
    # repeated products (much cheaper than pow on arrays)
    T = np.empty((m, q + 1))
    S = np.empty((m, q + 1))
    T[:, 0] = S[:, 0] = 1.0
    s = 1.0 - t
    for k in range(1, q + 1):
        T[:, k] = T[:, k - 1] * t
        S[:, k] = S[:, k - 1] * s
    B = _binomials(q) * T * S[:, ::-1]
    # d/dt B^{r}_i = r (B^{r-1}_{i-1} - B^{r-1}_i): apply the difference "lift" nu times
    for _ in range(nu):
        D = np.zeros((m, B.shape[1] + 1))
        D[:, 1:] += B
        D[:, :-1] -= B
        B = D
    # Falling factorial p (p-1) ... (p-nu+1) collects the r factors of the lifts
    fact = float(np.prod(np.arange(p, p - nu, -1))) if nu > 0 else 1.0
    return fact * B


def tensor_basis(p, u, v, order=0):
    """
    Tensor-product Bernstein basis of a degree-(p, p) patch, flattened.

    Parameters
    ----------
    p : int
        Degree in both directions.
    u, v : array_like, shape (m,)
        Local patch parameters.
    order : {0, 1, 2}
        Highest derivative order returned.

    Returns
    -------
    dict of ndarray, each (m, (p+1)**2)
        'B' always; 'Bu', 'Bv' if order >= 1; 'Buu', 'Buv', 'Bvv' if order >= 2.
        Column a = i*(p+1) + j multiplies control point P_ij.
    """
    U = [bernstein(p, u, k) for k in range(order + 1)]
    V = [bernstein(p, v, k) for k in range(order + 1)]
    m = U[0].shape[0]

    def outer(a, b):  # (m, p+1) x (m, p+1) -> (m, (p+1)^2) with index i*(p+1)+j
        return (a[:, :, None] * b[:, None, :]).reshape(m, -1)

    out = {"B": outer(U[0], V[0])}
    if order >= 1:
        out["Bu"] = outer(U[1], V[0])
        out["Bv"] = outer(U[0], V[1])
    if order >= 2:
        out["Buu"] = outer(U[2], V[0])
        out["Buv"] = outer(U[1], V[1])
        out["Bvv"] = outer(U[0], V[2])
    return out


@lru_cache(maxsize=None)
def elevation_matrix(p, q):
    """
    Degree elevation p -> q (q >= p) of a Bézier curve, shape (q+1, p+1).

    E[j, l] = C(p, l) C(q-p, j-l) / C(q, j): the elevated curve is identical to the
    original one, so this map is exact (used for p-refinement and for gluing
    patches of different degree).
    """
    if q < p:
        raise ValueError(f"cannot elevate degree {p} to lower degree {q}")
    E = np.zeros((q + 1, p + 1))
    r = q - p
    for j in range(q + 1):
        for l in range(max(0, j - r), min(p, j) + 1):
            E[j, l] = comb(p, l) * comb(r, j - l) / comb(q, j)
    E.setflags(write=False)
    return E


def restriction_matrix(p, a, b, q=None):
    """
    Control points of a degree-p curve restricted to [a, b], elevated to degree q.

    The restricted curve c(a + (b - a) s), s in [0, 1], has control points given by
    the blossom values f(a, .., a, b, .., b) (p-k copies of a, k copies of b):

        M[k, l] = sum_i  B^k_i(b) * B^{p-k}_{l-i}(a)

    With a > b the restricted curve runs backwards, so the same matrix also
    re-orients an edge. Returns shape (q+1, p+1); q defaults to p.
    """
    M = np.zeros((p + 1, p + 1))
    for k in range(p + 1):
        Bb = bernstein(k, b)[0]  # B^k_i(b), i = 0..k
        Ba = bernstein(p - k, a)[0]  # B^{p-k}_j(a), j = 0..p-k
        # l = i + j: convolution of the two coefficient rows
        M[k] = np.convolve(Bb, Ba)
    if q is not None and q != p:
        M = elevation_matrix(p, q) @ M
    return M


@lru_cache(maxsize=None)
def gram_matrices(p):
    """
    Exact 1-D integrals int_0^1 B^(r)_i(t) B^(r)_k(t) dt for r = 0, 1, 2.

    Gauss-Legendre with p+1 nodes integrates the degree <= 2p products exactly.
    Returns (M0, M1, M2), each (p+1, p+1).
    """
    x, w = np.polynomial.legendre.leggauss(p + 1)
    t, w = 0.5 * (x + 1.0), 0.5 * w
    out = []
    for r in range(3):
        B = bernstein(p, t, r)
        G = (B * w[:, None]).T @ B
        G.setflags(write=False)
        out.append(G)
    return tuple(out)


@lru_cache(maxsize=None)
def thin_plate_matrix(p):
    """
    Thin-plate (bending) energy of a degree-(p, p) patch in its own parameters,

        E(P) = int_0^1 int_0^1 |S_uu|^2 + 2 |S_uv|^2 + |S_vv|^2  du dv = P^T K P,

    per coordinate, as a ((p+1)^2, (p+1)^2) matrix in the flattened index.
    """
    M0, M1, M2 = gram_matrices(p)
    K = np.kron(M2, M0) + 2.0 * np.kron(M1, M1) + np.kron(M0, M2)
    K.setflags(write=False)
    return K


@lru_cache(maxsize=None)
def mass_matrix(p):
    """int int S^2 du dv = P^T M P per coordinate, ((p+1)^2, (p+1)^2)."""
    M0 = gram_matrices(p)[0]
    M = np.kron(M0, M0)
    M.setflags(write=False)
    return M


def lobatto_nodes(p):
    """p+1 Chebyshev-Lobatto nodes on [0, 1] (symmetric, include both ends)."""
    if p == 0:
        return np.array([0.5])
    return 0.5 * (1.0 - np.cos(np.pi * np.arange(p + 1) / p))


@lru_cache(maxsize=None)
def interpolation_matrix(p):
    """
    Inverse of the Bernstein collocation matrix at the Lobatto nodes, (p+1, p+1).

    Control points interpolating samples F at the nodes are C @ F (per direction).
    Because the node set is symmetric and contains both ends, two patches that share
    an edge and sample the same function along it get identical edge control points.
    """
    C = np.linalg.inv(bernstein(p, lobatto_nodes(p)))
    C.setflags(write=False)
    return C
