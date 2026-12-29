"""
Sparse linear algebra: SPD factorisations and equality-constrained least squares.

The normal equations of a fit are sparse and symmetric positive definite (the
regularisation makes them definite even where there are no data). They are
factorised with CHOLMOD when scikit-sparse is installed, else with SuperLU in
symmetric mode.

G1 continuity adds linear equality constraints G y = d, homogeneous and possibly
redundant (several contacts constrain the same control points around a vertex).
They are solved with the method of multipliers (augmented Lagrangian): one
factorisation of K = H + rho G^T G, then cheap back-substitutions

    K y_k = g - G^T lambda_k + rho G^T d,      lambda_{k+1} = lambda_k + rho (G y_k - d),

which converge to the exact constrained solution (redundant rows are harmless) at
a rate set by rho. The final K also gives the posterior covariance of the fit in
the limit of large rho (`SPDSolver.solve` on sensitivity vectors).
"""

import warnings

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

__all__ = ["SPDSolver", "solve_constrained"]

try:  # optional, much faster for large models
    from sksparse.cholmod import cholesky as _cholmod
except ImportError:  # pragma: no cover
    _cholmod = None


class SPDSolver:
    """Factorisation of a sparse symmetric positive definite matrix."""

    def __init__(self, A):
        A = sp.csc_matrix(A)
        self.shape = A.shape
        if _cholmod is not None:
            self._f = _cholmod(A)
            self._solve = self._f
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", sp.SparseEfficiencyWarning)
                self._f = spla.splu(A, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0,
                                    options={"SymmetricMode": True})
            self._solve = self._f.solve

    def solve(self, b):
        return self._solve(np.asarray(b, dtype=float))

    @property
    def factor_nnz(self):
        """Stored nonzeros of the factor(s): its memory is about 12 bytes per nonzero."""
        if _cholmod is not None:
            return int(self._f.L().nnz)
        return int(self._f.nnz)  # SuperLU: L + U, without building copies of them


def solve_constrained(H, g, G=None, d=None, rho=None, rtol=1e-11, max_iter=200, lam0=None):
    """
    Minimise 1/2 y^T H y - g^T y subject to G y = d.

    Parameters
    ----------
    H : sparse (n, n), symmetric positive definite on the null space of G
    g : ndarray (n,)
    G : sparse (r, n), optional
        Constraint rows (redundancy allowed).
    d : ndarray (r,), optional
        Right-hand side (zeros if None).
    rho : float, optional
        Penalty; default 1e3 times the ratio of the mean diagonals of H and G^T G.
    rtol : float
        Stop when max |G y - d| <= rtol * max |y|.
    lam0 : ndarray (r,), optional
        Start multipliers (e.g. those of the previous outer iteration of a fit, whose
        constraints are the same): far fewer iterations when the problem changed little.

    Returns
    -------
    y : ndarray (n,)
    info : dict
        'solver' (factorisation of the final matrix), 'iterations', 'violation',
        'multipliers' (the final lambda, for a warm start).
    """
    if G is None or G.shape[0] == 0:
        f = SPDSolver(H)
        return f.solve(g), {"solver": f, "iterations": 0, "violation": 0.0}
    G = sp.csr_matrix(G)
    d = np.zeros(G.shape[0]) if d is None else np.asarray(d, dtype=float)
    GtG = (G.T @ G).tocsc()
    if rho is None:
        rho = 1e3 * H.diagonal().mean() / max(GtG.diagonal().mean(), 1e-300)
    f = SPDSolver(H + rho * GtG)
    lam = np.zeros(G.shape[0]) if lam0 is None else np.array(lam0, dtype=float)
    rhs0 = g + rho * (G.T @ d)
    viol = np.inf
    for it in range(1, max_iter + 1):
        y = f.solve(rhs0 - G.T @ lam)
        res = G @ y - d
        viol = np.abs(res).max()
        if viol <= rtol * max(np.abs(y).max(), 1e-300):
            break
        lam += rho * res
    return y, {"solver": f, "iterations": it, "violation": viol, "rho": rho, "multipliers": lam}
