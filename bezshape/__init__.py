"""
bezshape: asteroid shape models from point clouds with piecewise Bézier surfaces.

A closed body is a forest of tensor-product Bézier patches on the six faces of a
cube (cubed sphere), with independent h-refinement (patch splitting) and
p-refinement (degree elevation) per patch. Fits are weighted by the full 3x3
covariance of every point, keep the surface exactly C0 or G1, and can run on the
whole body or on a region only, leaving the rest unchanged. Optional photometry
fits slopes and an albedo field jointly with the geometry.

Main entry points
-----------------
BezierShape          the surface model (shape.py)
PointCloud           points with covariances (cloud.py)
fit, adapt           global / local least-squares fits, residual-driven refinement
project              foot points on the surface
normal_sigma         formal 1-sigma of the surface along its normal
PhotometricData      reflectance observations; Lambert, LommelSeeliger, LunarLambert
polyhedron_gravity, surface_slopes   gravity and slopes of the fitted body
simulate             synthetic truth bodies, observers, sensors and point clouds
"""

from .cloud import PointCloud, load_obj, load_points
from .continuity import continuity_defects
from .fitting import FitOptions, FitResult, adapt, fit, normal_sigma, residual_stats
from .photometry import Lambert, LommelSeeliger, LunarLambert, PhotometricData
from .projection import project
from .shape import BezierShape

__version__ = "0.1.0"

__all__ = [
    "BezierShape",
    "PointCloud",
    "load_obj",
    "load_points",
    "fit",
    "adapt",
    "FitOptions",
    "FitResult",
    "residual_stats",
    "normal_sigma",
    "project",
    "continuity_defects",
    "PhotometricData",
    "Lambert",
    "LommelSeeliger",
    "LunarLambert",
]
