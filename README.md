# Point-Cloud-Shape-Reconstruction

MATLAB scripts and sample asteroid shape data for reconstructing smooth Bézier surfaces from unstructured 3D point clouds.

## Overview

This repository contains workflows to:

- Load asteroid mesh files (`.obj`) and convert them to noisy/downsampled point clouds (`.mat`).
- Segment point clouds into clusters using K-means.
- Fit Bézier surfaces to each point cloud (or cluster) using:
  - Linear least squares (LLS), and
  - Non-linear least squares (NLLS), based on Lifton et al. (2020).
- Visualize reconstructed surfaces against the original point-cloud samples.

## Repository Contents

- `Generate_pc.m`: converts mesh vertices to point clouds and performs K-means extraction.
- `Bezier_ITOKAWA.m`: preprocessing + Bézier fitting for an Itokawa cluster.
- `Bezier_BENNU.m`: preprocessing + Bézier fitting for Bennu point-cloud data.
- `bezier_stitching.m`: cluster-wise fitting and stitching-oriented workflow (Eros example).
- `Bezier_original.m`: baseline/demo script for LLS vs NLLS Bézier fitting.
- `*.obj`, `*.mat`: included example meshes and point-cloud datasets.

## Requirements

- MATLAB (tested conceptually with modern releases supporting:
  - `pca`,
  - `kmeans`,
  - `delaunayTriangulation`,
  - `internal.stats.parseArgs` used by included fitting routines).

## Quick Start

1. Open this folder in MATLAB.
2. Run point-cloud generation / clustering:

   ```matlab
   Generate_pc
   ```

3. Run a fitting workflow, for example:

   ```matlab
   Bezier_ITOKAWA
   ```

4. For alternate data/scripts:

   ```matlab
   Bezier_BENNU
   % or
   bezier_stitching
   ```

## Notes

- Scripts are currently organized as experiment-style entry points (top-level script + local helper functions).
- Some scripts assume specific `.mat` variable names; review load/save blocks before swapping custom data.

## Citation

If you use or adapt this work, please cite the underlying fitting method:

- Lifton, J., Liu, T., & McBride, J. (2020). *Non-Linear Least Squares Fitting of Bézier Surfaces to Unstructured Point Clouds*. AIMS Mathematics, 6(4), 3142–3159.

## License

This project is licensed under the MIT License. See `LICENSE` for details.
