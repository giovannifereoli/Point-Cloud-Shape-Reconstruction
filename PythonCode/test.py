import numpy as np
from scipy.optimize import minimize
import matplotlib.pyplot as plt
from tqdm import tqdm
from scipy.optimize import basinhopping
from scipy.spatial import Delaunay
from sklearn.cluster import KMeans
from scipy.spatial import Delaunay
from scipy.optimize import dual_annealing


# K-means to intialize in the point cloud a certain number of regions. That Fit tose whise points to a bezier surface


def bernstein_poly(i, n, t):
    """Bernstein polynomial."""
    from scipy.special import comb

    return comb(n, i) * (t**i) * ((1 - t) ** (n - i))


def bezier_surface(control_points, u, v):
    """Compute the Bézier surface point given control points and parameters u, v."""
    m, n = control_points.shape[:2]
    point = np.zeros(3)
    for i in range(m):
        for j in range(n):
            basis_u = bernstein_poly(i, m - 1, u)
            basis_v = bernstein_poly(j, n - 1, v)
            point += basis_u * basis_v * control_points[i, j]
    return point


def fit_bezier_surface(points, control_points_initial, m, n):
    """Fit a Bézier surface to a set of 3D points using least squares."""

    def loss(control_points_flat):
        control_points = control_points_flat.reshape((m, n, 3))
        residuals = []
        for u, v, x, y, z in points:
            bezier_point = bezier_surface(control_points, u, v)
            residuals.append(np.linalg.norm(bezier_point - np.array([x, y, z])))
        return np.sum(np.square(residuals))

    print("Starting optimization for one Bézier surface...")
    result = minimize(
        loss, control_points_initial.ravel(), method="L-BFGS-B", options={"disp": True}
    )  # Enable verbose output

    # Define the local optimizer
    # minimizer_kwargs = {"method": "SLSQP", "options": {"disp": True}}

    # Perform Basin Hopping optimization
    # result = basinhopping(
    #    loss,
    #    control_points_initial.ravel(),
    #    minimizer_kwargs=minimizer_kwargs,
    #    niter=50,  # Number of hopping iterations
    #    disp=True,  # Enable verbose output
    # )

    print("Optimization completed.")
    return result.x.reshape((m, n, 3))


''''
def fit_bezier_surface_dual_annealing(points, control_points_initial, m, n):
    """
    Fit a Bézier surface to a set of 3D points using Dual Annealing optimization.

    Parameters:
        points (ndarray): Input point cloud [u, v, x, y, z].
        control_points_initial (ndarray): Initial guess for control points (m x n x 3).
        m (int): Number of control points in the u-direction.
        n (int): Number of control points in the v-direction.

    Returns:
        ndarray: Fitted control points (m x n x 3).
    """

    def loss(control_points_flat):
        """
        Loss function to minimize: squared residuals between the surface and points.
        """
        control_points = control_points_flat.reshape((m, n, 3))
        residuals = []
        for u, v, x, y, z in points:
            bezier_point = bezier_surface(control_points, u, v)
            residuals.append(np.linalg.norm(bezier_point - np.array([x, y, z])))
        return np.sum(np.square(residuals))

    # Define bounds for control points (e.g., based on point cloud range)
    bounds = []
    for _ in range(m * n):
        bounds.extend(
            [
                (points[:, 2].min(), points[:, 2].max()),  # x bounds
                (points[:, 3].min(), points[:, 3].max()),  # y bounds
                (points[:, 4].min(), points[:, 4].max()),  # z bounds
            ]
        )

    # Callback to display iteration progress
    iteration = 0

    def callback(x, f, context=None):
        nonlocal iteration
        iteration += 1
        print(f"Iteration: {iteration}, Loss: {f:.6f}")

    # Run Dual Annealing
    print("Starting Dual Annealing optimization for Bézier surface fitting...")
    result = dual_annealing(
        loss,
        bounds=bounds,
        maxiter=1000,  # Maximum iterations (adjust as needed)
        initial_temp=5230.0,  # Starting temperature (default: high value for exploration)
        callback=callback,  # Enable iteration display
    )
    print("Optimization completed.")
    return result.x.reshape((m, n, 3))
'''


def partition_point_cloud(point_cloud, num_surfaces):
    """
    Partition the point cloud into regions using clustering.

    Parameters:
        point_cloud (ndarray): The 3D point cloud as an Nx3 array of [x, y, z] points.
        num_surfaces (int): The number of desired partitions (clusters).

    Returns:
        partitions (list): A list of partitions, each containing points for a cluster.
    """
    # Cluster the point cloud into `num_surfaces` groups
    kmeans = KMeans(n_clusters=num_surfaces, random_state=42)
    labels = kmeans.fit_predict(point_cloud[:, 2:5])  # Clustering in 3D space

    # Create partitions based on cluster labels
    partitions = [point_cloud[labels == i] for i in range(num_surfaces)]

    print(f"Partitioned the point cloud into {num_surfaces} regions.")
    return partitions


def main():
    # Create a 2D grid
    g = 100  # Grid size
    x, y = np.meshgrid(np.arange(1, g + 1), np.arange(1, g + 1))

    # Frequency-domain Gaussian filter
    gaussian_filter = np.exp(
        -(np.minimum(x - 1, g - x + 1) ** 2 + np.minimum(y - 1, g - y + 1) ** 2) / 2
    )

    # Apply random noise in the Fourier domain
    z_freq = gaussian_filter * np.fft.fft2(np.random.randn(g, g))

    # Inverse Fourier transform to get spatial-domain rough surface
    z = np.fft.ifft2(z_freq).real

    # Normalize the surface
    z = z - np.min(z)
    z = z / np.max(z)  # Scale between 0 and 1

    # Normalize x and y coordinates (u and v)
    u = (x - 1) / (g - 1)
    v = (y - 1) / (g - 1)

    # Flatten the arrays and stack into a point cloud
    point_cloud = np.column_stack(
        (u.flatten(), v.flatten(), x.flatten(), y.flatten(), z.flatten())
    )

    # Visualize the generated point cloud
    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(
        point_cloud[:, 0 + 2],
        point_cloud[:, 1 + 2],
        point_cloud[:, 2 + 2],
        c=point_cloud[:, 2 + 2],
        cmap="viridis",
        s=5,
    )
    ax.set_xlabel("U")
    ax.set_ylabel("V")
    ax.set_zlabel("Z")
    plt.show()

    # Partition the point cloud into regions
    num_surfaces = 5  # Number of Bézier surfaces
    print(f"Partitioning point cloud into {num_surfaces} regions...")
    partitions = partition_point_cloud(point_cloud, num_surfaces)

    # Fit Bézier surfaces
    fitted_surfaces = []
    m, n = 6, 6  # Bézier surface degree (order = degree + 1)
    print("Fitting Bézier surfaces...")
    for i, partition in enumerate(tqdm(partitions, desc="Fitting Bézier surfaces")):
        print(f"Fitting surface {i + 1} of {num_surfaces}...")
        control_points_initial = np.random.rand(m, n, 3)  # Initial guess
        fitted_surface = fit_bezier_surface(partition, control_points_initial, m, n)
        fitted_surfaces.append(fitted_surface)
        print(f"Surface {i + 1} fitted successfully.")

    # Visualize results
    print("Visualizing results...")
    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")
    for partition, surface in zip(partitions, fitted_surfaces):
        # Plot original points
        ax.scatter(
            partition[:, 2], partition[:, 3], partition[:, 4], label="Point Cloud"
        )

        # Plot fitted Bézier surface
        u = np.linspace(0, 1, 20)
        v = np.linspace(0, 1, 20)
        u, v = np.meshgrid(u, v)
        u, v = u.flatten(), v.flatten()
        surface_points = np.array(
            [bezier_surface(surface, u[i], v[i]) for i in range(len(u))]
        )
        ax.plot_trisurf(
            surface_points[:, 0], surface_points[:, 1], surface_points[:, 2], alpha=0.5
        )

    ax.legend()
    plt.show()
    print("Visualization complete.")


if __name__ == "__main__":
    main()
