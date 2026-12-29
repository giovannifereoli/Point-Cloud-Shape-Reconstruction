# Method

This page states the model and the estimator implemented in `bezshape`. The code
comments refer to the same symbols. A shorter version with results is the Engineering
Note in [`paper/`](../paper/).

## 1. Shape model

### Patch layout

A closed body is parameterized on the surface of the cube $[-1,1]^3$. Each of the six
faces has face parameters $(s,t)\in[0,1]^2$ and is cut into $n_r\times n_r$ root
patches. Every root patch is the root of a quadtree, so a patch (a *leaf*) is

$$
(f,\ \ell,\ i,\ j),\qquad 0\le i,j< n_r 2^\ell ,
$$

covering $[ih,(i+1)h]\times[jh,(j+1)h]$ of face $f$ with $h=1/(n_r2^\ell)$. Its local
parameters are $u=s/h-i$, $v=t/h-j$. An open surface (a terrain patch) uses one face
only (`topology="plane"`).

Adjacency is computed on an integer lattice laid over the cube surface
($R=n_r 2^{24}$ points per face side). Every leaf corner is a lattice point, so shared
edges, hanging nodes (a coarse edge against two finer ones) and the eight cube corners
are found exactly, without tolerances. A *contact* is a segment shared by two leaves,
with its parameter interval on each side.

### Patches

Every leaf carries a tensor-product Bézier patch of degree $p$ (per leaf):

$$
\mathbf S(u,v)=\sum_{a=0}^{p}\sum_{b=0}^{p}B_a^p(u)\,B_b^p(v)\,\mathbf P_{ab},
\qquad B_a^p(u)=\binom{p}{a}u^a(1-u)^{p-a}.
$$

* **h-refinement** splits a leaf into four by de Casteljau subdivision: the surface
  does not change.
* **p-refinement** raises the degree by exact degree elevation: the surface does not
  change.
* Along a hanging edge the finer leaf must have at least the degree of the coarser one
  (its edge must reproduce a piece of the coarse edge); `refine` and `elevate` enforce
  this automatically.

### Start: the reference ellipsoid

`BezierShape.from_cloud` fits an ellipsoid to the cloud (centroid, principal axes,
least-squares semi-axes) and maps the cube to it through the equiangular cubed-sphere
map. The patches interpolate the ellipsoid at Gauss–Lobatto nodes. This is the *prior*
shape of the first fit.

## 2. Continuity

### C0: exact, by elimination

On a contact the two boundary curves must coincide. The side of the finer leaf (or,
at equal size, of the higher degree) is the *slave*: its edge control points are a
fixed linear combination of the *master*'s,

$$
\mathbf e_\text{slave}=\mathbf E(p_m\!\to\!p_s)\,\mathbf R(t_0,t_1)\,\mathbf e_\text{master},
$$

with $\mathbf R$ the restriction (blossoming) of a Bézier curve to $[t_0,t_1]$ and
$\mathbf E$ the degree elevation. A union-find over all relations, with chains of
slaves resolved recursively, gives a sparse basis

$$
\mathbf x=\mathbf Z\,\mathbf y
$$

from the master control points $\mathbf y$ to all control points $\mathbf x$. Fits are
done in $\mathbf y$, so every model is C0 by construction (gaps $\sim10^{-13}$ m).

### G1: linear constraints

On a contact with inward cross-boundary derivatives $\mathbf D_A,\mathbf D_B$ (per
lattice unit) and edge derivative $\mathbf E'$, the tangent planes agree if

$$
\frac{\mathbf D_A(t)}{h_A}+\frac{\mathbf D_B(t)}{h_B}+\alpha(x)\,\frac{\mathbf E'(t)}{L}=\mathbf 0 .
$$

* $\alpha=0$ is parametric C1 across the edge (the faces unfolded flat).
* At the eight cube corners three patches meet (extraordinary vertices of valence
  $n=3$). Along a cube edge leaving a corner,
  $\alpha(x)=\alpha_0\max(0,1-x/L_r)$ with $\alpha_0=-2\cos(2\pi/n)=1$ and $L_r$ one
  root patch. $\alpha$ depends on the position $x$ only, not on the leaf layout, so a
  refined G1 model is still G1 and a local re-fit stays feasible.
* The identity is a polynomial of degree $q=\max(p_A,p_B)$: its $q+1$ Bernstein
  coefficients give $q+1$ linear rows per coordinate, $\mathbf C\mathbf Z\mathbf y=\mathbf 0$.
  The rows are homogeneous and may be redundant around vertices.

The constrained least-squares problem is solved by the method of multipliers
(augmented Lagrangian): one sparse factorization of
$\mathbf K=\mathbf H+\rho\,\mathbf G^\mathsf T\mathbf G$, then back-substitutions

$$
\mathbf K\mathbf y_k=\mathbf g-\mathbf G^\mathsf T\boldsymbol\lambda_k+\rho\,\mathbf G^\mathsf T\mathbf d,
\qquad
\boldsymbol\lambda_{k+1}=\boldsymbol\lambda_k+\rho(\mathbf G\mathbf y_k-\mathbf d),
$$

converge to the exact constrained solution; redundant rows are harmless. The
multipliers of one outer iteration start the next. Normal jumps across patch
boundaries are $\sim10^{-7}$ degrees.

## 3. Estimator

### Data

Each point $\mathbf x_k$ has its own covariance $\boldsymbol\Sigma_k$ (`PointCloud`
accepts a scalar, per-point variances, a common $3\times3$, per-point diagonals or full
$N\times3\times3$ covariances).

### Objective

With foot points $\mathbf S_k=\mathbf S(u_k,v_k)$ and outward unit normals
$\mathbf n_k$:

$$
J=\sum_k \mathbf r_k^\mathsf T\mathbf W_k\mathbf r_k
+\lambda\sum_\ell h_\ell^{-2}\,\|\mathbf x_\ell-\mathbf x_\ell^\text{ref}\|_{\mathbf K_\text{tp}}^2
+\lambda\sum_e\kappa_e\,\|\mathbf C_e(\mathbf x-\mathbf x^\text{ref})\|^2
+\varepsilon\sum_\ell h_\ell^{2}\,\|\mathbf x_\ell-\mathbf x_\ell^\text{ref}\|_{\mathbf M}^2 ,
\qquad \mathbf r_k=\mathbf x_k-\mathbf S_k .
$$

**Weights.** Eliminating the foot-point parameters to first order (Gauss–Newton of the
full problem in $(\mathbf x,u,v)$) leaves the normal component of the residual with its
Mahalanobis variance:

$$
\mathbf W_k=\frac{\mathbf n_k\mathbf n_k^\mathsf T}{\mathbf n_k^\mathsf T\boldsymbol\Sigma_k\mathbf n_k}+\tau\,\boldsymbol\Sigma_k^{-1}.
$$

The first term is the point-to-plane information of an anisotropic point; the small
$\tau$ (`damping`, 0.05) steadies the iteration. The first iteration from the
reference ellipsoid uses the point-to-point weight $\boldsymbol\Sigma_k^{-1}$ with
radial parameters.

**Thin plate.** $\mathbf K_\text{tp}=\mathbf M_2\otimes\mathbf M_0+2\,\mathbf M_1\otimes\mathbf M_1+\mathbf M_0\otimes\mathbf M_2$
(Gram matrices of Bernstein derivatives) penalizes the bending of the *change* from the
reference shape, per patch; $h_\ell^{-2}$ makes it the same continuous energy whatever
the patch size.

**Edge bending (C0 only).** The thin-plate energy is a sum over patches, so with C0
stitching a crease along a patch edge would cost nothing and poorly observed edges
fold. The edge term closes the gap as in C0 interior-penalty methods for fourth-order
problems: $\mathbf C_e$ are the G1 rows of edge $e$ (a second difference of the control
net across the edge), weighted
$\kappa_e=4q^2(q-1)/\big((q+1)h_e^2\big)$, the cost of the same second difference
inside a patch. It is soft: data that call for a crease get one. On Itokawa
(`examples/02_itokawa_global.py`) it lowers the largest normal jump of the C0 model from
167° to 42° and the largest distance to the truth from 5.4 m to 2.7 m.

**Scale.** $\lambda=\bar w\,l_c^4$ and $\varepsilon=\epsilon_r\bar w$, with $\bar w$ the
data information per unit face area and $l_c$ (`smoothing`, face units) a cut-off
length: corrections longer than $l_c$ follow the data, shorter ones are damped. $\bar w$
is part of the prior: the first fit stores it on the shape and later fits (global or
local) reuse it, so new dense data resolve finer detail where they are instead of
raising the smoothing.

**Continuation.** $l_c$ starts at 0.1 and halves every iteration down to its target, so
the surface approaches the data before it may bend (no folds from a far start).

### Iteration

1. Weights at the current foot points.
2. Sparse normal equations, block by block (one BLAS product per patch).
3. Reduction to the free masters: $\mathbf Z^\mathsf T\mathbf H\mathbf Z$.
4. Constrained solve (C0: one factorization; G1: augmented Lagrangian).
5. New foot points: Mahalanobis-metric Newton projection in face parameters, crossing
   patches and cube faces, seeded from a k-d tree of patch samples (on a closed body,
   after the continuation, from the previous foot points). Points are projected in chunks of
   8192 and assembled patch by patch, so the working memory does not grow with the
   cloud.

The fit stops when the normalized RMS residual changes by less than `tol`; the best
iterate after the continuation is kept (a safeguard when the residual creeps up).
Robust losses (Huber, Cauchy) reweight outliers.

### Local fits

With a `region` (a set of leaves), only the masters whose support lies inside the
region are free; the others are moved to the right-hand side. G1 rows that touch a free
master are kept with their inhomogeneous right-hand side. The leaves outside the region
are therefore bit-for-bit unchanged and the continuity across the region border holds
exactly. Only the points whose foot points lie in the region or in one ring of patches
around it are followed, so the cost scales with the region.

### Formal uncertainty

The factorized reduced normal matrix $\mathbf A$ gives the formal (noise-only)
covariance of the free masters, $\mathbf A^{-1}$ (exact for C0, the large-$\rho$ limit
for G1). The normal 1σ of the surface at $(u,v)$ is
$\sigma_n^2=\mathbf q^\mathsf T\mathbf A^{-1}\mathbf q$ with
$\mathbf q=\mathbf Z_F^\mathsf T(\mathbf B(u,v)\otimes\mathbf n)$ (`normal_sigma`). It
does not include the representation error of the model (detail finer than the
patches), so actual errors exceed it where the surface is rougher than the model.

## 4. Photometry

An observation is a reflectance $I_k$ at a surface point under Sun direction
$\mathbf s_k$ and view direction $\mathbf o_k$:

$$
I_k=A(\mathbf x_k)\,R(\mu_{0k},\mu_k,\alpha_k),\qquad \mu_0=\mathbf n\cdot\mathbf s,\ \mu=\mathbf n\cdot\mathbf o .
$$

$R$ is Lambert, Lommel–Seeliger or lunar-Lambert ($L(\alpha)=e^{-\alpha/60^\circ}$);
the albedo $A$ is a scalar Bézier field on the same patches. With
$\mathbf N=\mathbf S_u\times\mathbf S_v$ and
$\mathbf w=A(\mathbf I-\mathbf n\mathbf n^\mathsf T)(R_{\mu_0}\mathbf s+R_\mu\mathbf o)/|\mathbf N|$,
the Jacobian with respect to control point $\mathbf P_a$ is

$$
\frac{\partial I}{\partial\mathbf P_a}=B_{a,u}\,(\mathbf S_v\times\mathbf w)+B_{a,v}\,(\mathbf w\times\mathbf S_u),
\qquad \frac{\partial I}{\partial A_a}=B_a R .
$$

The joint fit adds the photometric Gauss–Newton blocks (Huber-weighted,
Levenberg–Marquardt damped) to the geometric ones, after a geometry-only stage.
Several illumination geometries separate slope from albedo.

## 5. Gravity and slopes

The tessellated model (watertight by construction: vertices on face edges are merged
through their lattice positions) gives the constant-density polyhedron gravity of
Werner and Scheeres; slopes are the angles between the outward normal and the opposite
of gravity plus the centrifugal acceleration of a uniform spin.

## 6. Simulation

`bezshape.simulate` produces point clouds of a known truth (an OBJ shape model or an
analytic lumpy body): observer positions (global sphere, local cap), a sensor
covariance model (`Lidar`: range noise along the line of sight and pointing noise
across it; `Stereo`: depth noise growing with range squared), z-buffer visibility and
occlusion per observer, noise drawn from each covariance, optional gross outliers, and
photometric images (I/F from a reflectance law and an albedo field, with cast shadows).
