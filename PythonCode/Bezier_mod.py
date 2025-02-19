import numpy as np
from scipy.special import comb
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


def rsrf(n):
    """Generate rough surface data."""
    x, y = np.meshgrid(np.arange(1, n + 1), np.arange(1, n + 1))
    z = np.fft.ifft2(
        np.exp(
            -(
                (np.minimum(x - 1, n - x + 1) ** 2 + np.minimum(y - 1, n - y + 1) ** 2)
                / 2
            )
        )
        * np.fft.fft2(np.random.randn(n, n))
    )
    z = np.real(z).flatten() - np.min(np.real(z))
    return np.column_stack(
        [(x.flatten() - 1) / (n - 1), (y.flatten() - 1) / (n - 1), z / np.max(z)]
    )


def bctp(n):
    """Compute binomial coefficients up to order n."""
    return np.array([comb(n, k) for k in range(n + 1)])


def bsfit(x, n=4, u=None, v=None, **kwargs):
    """
    Fit a Bézier surface to a given dataset.

    Parameters:
        x : numpy.ndarray
            Data points to fit the surface to.
        n : int, optional
            Surface order (default is 4).
        u : numpy.ndarray, optional
            Knot vector for the first parameter.
        v : numpy.ndarray, optional
            Knot vector for the second parameter.
        kwargs : dict, optional
            Additional parameters:
                'tol'   : Convergence tolerance during NLS iterations.
                'iter'  : Maximum number of Newton-Raphson iterations.
                'coef'  : Relaxation coefficients for knot permutation.
                'bico'  : Binomial coefficient vector of degree 'N+1'.
                'nlls'  : No-input-data query for NLLS fitting method.
                'plot'  : Generate convergence plot.

    Returns:
        idx : numpy.ndarray
            Best-fitting Bézier surface control points.
        res : float
            Residual error.
        u : numpy.ndarray
            Updated knot vector for U.
        v : numpy.ndarray
            Updated knot vector for V.
        val : numpy.ndarray
            Surface evaluation values.
    """
    m = x.shape[0]

    # Default parameter values
    tol = kwargs.get("tol", min(1e-4, np.sum(np.ptp(x, axis=0)) / (6 * m)))
    imax = kwargs.get("iter", 100)
    rlx = kwargs.get("coef", 0.5)
    b = kwargs.get("bico", 0)
    fig = kwargs.get("plot", 0)

    # Initialize knot vectors
    if u is None:
        u = (x[:, 0] - np.min(x[:, 0])) / np.ptp(x[:, 0])
    else:
        u = (np.array(u).flatten() - np.min(u)) / np.ptp(u)

    if v is None:
        v = (x[:, 1] - np.min(x[:, 1])) / np.ptp(x[:, 1])
    else:
        v = (np.array(v).flatten() - np.min(v)) / np.ptp(v)

    # Compute binomial coefficients
    if b == 0:
        b = bctp(n + 1)
    else:
        b = np.reshape(b * b[:, None], -1)

    # Basis functions initialization
    p = n + 1
    q = np.arange(p, 0, -1)
    r = np.arange(n + 1)
    s = n - r

    y = 1 - u
    z = 1 - v
    c = np.ones((m, p))
    d = np.ones_like(c)
    e = np.ones_like(c)
    f = np.ones_like(c)

    for i in range(n, 0, -1):
        c[:, i - 1] = c[:, i] * u
        d[:, i - 1] = d[:, i] * v
        e[:, i - 1] = e[:, i] * y
        f[:, i - 1] = f[:, i] * z

    # Assemble Bernstein matrix
    a = (
        b
        * np.reshape(np.tile(c[:, q - 1] * e, (p, 1)), (m, -1))
        * np.tile(d[:, q - 1] * f, (1, p))
    )

    # Solve least squares system
    idx = np.linalg.lstsq(a.T @ a, a.T @ x, rcond=None)[0]
    res = np.linalg.norm(a @ idx - x) / m

    # Newton-Raphson iterations
    iter_count = 0
    prev_res = res

    while iter_count < imax:
        du = (
            b
            * np.reshape(
                np.tile(
                    r[:, None] * c[:, :-1] * e - c[:, q - 1] * s[:, None] * e[:, :-1],
                    (p, 1),
                ),
                (m, -1),
            )
            * np.tile(d[:, q - 1] * f, (1, p))
        ) @ idx
        dv = (
            b
            * np.reshape(np.tile(c[:, q - 1] * e, (p, 1)), (m, -1))
            * np.tile(
                r[:, None] * d[:, :-1] * f - s[:, None] * d[:, q - 1] * f[:, :-1],
                (1, p),
            )
        ) @ idx

        u -= rlx * np.sum(du * (a @ idx - x), axis=1) / np.sum(du**2, axis=1)
        v -= rlx * np.sum(dv * (a @ idx - x), axis=1) / np.sum(dv**2, axis=1)

        u = (u - np.min(u)) / np.ptp(u)
        v = (v - np.min(v)) / np.ptp(v)

        # Recalculate basis functions and Bernstein matrix
        y = 1 - u
        z = 1 - v
        for i in range(n, 0, -1):
            c[:, i - 1] = c[:, i] * u
            d[:, i - 1] = d[:, i] * v
            e[:, i - 1] = e[:, i] * y
            f[:, i - 1] = f[:, i] * z

        a = (
            b
            * np.reshape(np.tile(c[:, q - 1] * e, (p, 1)), (m, -1))
            * np.tile(d[:, q - 1] * f, (1, p))
        )
        idx = np.linalg.lstsq(a.T @ a, a.T @ x, rcond=None)[0]
        res = np.linalg.norm(a @ idx - x) / m

        if abs(res - prev_res) < tol:
            break
        prev_res = res
        iter_count += 1

    # Return results
    val = a @ idx
    return idx, res, u, v, val


def bsval(x, u=None, v=None, b=None):
    """
    Evaluates a Bézier surface at given parameter values (u, v).

    Parameters:
        x : numpy.ndarray
            Control points array of shape (m, 3).
        u : numpy.ndarray, optional
            Knot vector for the first parameter (default: uniform grid).
        v : numpy.ndarray, optional
            Knot vector for the second parameter (default: uniform grid).
        b : numpy.ndarray, optional
            Precomputed binomial coefficients.

    Returns:
        x, y, z : numpy.ndarrays
            Evaluated surface coordinates.
    """
    m = x.shape[0]
    n = int(np.sqrt(m))

    # Generate default knot vectors if not provided
    if u is None or v is None:
        u, v = np.meshgrid(np.linspace(0, 1, 100), np.linspace(0, 1, 100))
        u, v = u.flatten(), v.flatten()
        p = 10000
    else:
        u = np.asarray(u).flatten()
        v = np.asarray(v).flatten()
        p = len(u)

        # Normalize out-of-range values
        if np.any(u < 0) or np.any(u > 1):
            u = (u - np.min(u)) / (np.max(u) - np.min(u))
        if np.any(v < 0) or np.any(v > 1):
            v = (v - np.min(v)) / (np.max(v) - np.min(v))

    # Compute binomial coefficients if not provided
    if b is None:
        b = bctp(n)
    else:
        b = np.reshape(b * b[:, None], -1)

    # Prepare basis functions
    uu = 1 - u
    vv = 1 - v
    u1 = np.ones((p, n))
    v1 = np.ones((p, n))
    u2 = np.ones((p, n))
    v2 = np.ones((p, n))

    # Compute basis functions
    for i in range(n - 1, 0, -1):
        u1[:, i - 1] = u1[:, i] * u
        v1[:, i - 1] = v1[:, i] * v
        u2[:, i - 1] = u2[:, i] * uu
        v2[:, i - 1] = v2[:, i] * vv

    # Compute Bernstein matrix and evaluate surface
    B = b * np.reshape(np.tile(u1[:, ::-1] * u2, (n, 1)), (p, m))
    B = B * np.tile(v1[:, ::-1] * v2, (1, n))
    result = B @ x

    # Format outputs
    if result.shape[1] == 3:
        n_check = int(np.sqrt(len(u)))
        if n_check == np.fix(n_check):
            return (
                result[:, 0].reshape(n_check, n_check),
                result[:, 1].reshape(n_check, n_check),
                result[:, 2].reshape(n_check, n_check),
            )
        else:
            return result[:, 0], result[:, 1], result[:, 2]
    else:
        return result


# Simulation parameters
n = 6  # Surface order
p = 40  # 'p x p' data points
q = 200  # 'q x q' query points

# Generate gridded data
x = rsrf(p)  # Create data to fit
u, v = np.meshgrid(np.linspace(0, 1, q), np.linspace(0, 1, q))

# Induce noise in data
x += (np.random.rand(p * p, 3) - 0.5) / p

# Best-fitting surface
import time

tic = time.time()
i, r1 = bsfit(x, n)  # LLS fitting
toc = time.time()
print(f"LLS fitting time: {toc - tic:.4f} seconds")

tic = time.time()
j, r2 = bsfit(x, n, plot=1)  # NLLS fitting
toc = time.time()
print(f"NLLS fitting time: {toc - tic:.4f} seconds")

# Evaluate surface fit
a, b, c = bsval(i, u, v)  # LLS evaluation
d, e, f = bsval(j, u, v)  # NLLS evaluation

# Plot LLS results
fig = plt.figure()
ax = fig.add_subplot(111, projection="3d")
ax.scatter(x[:, 0], x[:, 1], x[:, 2], c="k", s=3)
ax.plot_surface(a, b, c, edgecolor="none", alpha=0.8)
ax.set_title("LLS Bezier Surface Fitting")
plt.show()

# Store axis limits
xx = ax.get_xlim()
yy = ax.get_ylim()
zz = ax.get_zlim()

# Plot NLS results
fig = plt.figure()
ax = fig.add_subplot(111, projection="3d")
ax.scatter(x[:, 0], x[:, 1], x[:, 2], c="k", s=3)
ax.plot_surface(d, e, f, edgecolor="none", alpha=0.8)
ax.set_title("NLLS Bezier Surface Fitting")
ax.set_xlim(xx)
ax.set_ylim(yy)
ax.set_zlim(zz)
plt.show()
