# ==============================================================================
# FINITE-ELEMENT NUMERICAL TOOLS
# ==============================================================================
"""Mathematical engine used by step 3; this file is not run as a pipeline step.

INPUTS:  2D nodes, triangles, density, viscosity and angular frequencies.
OUTPUTS: Sparse matrices, complex velocity responses and validation results.

The numbered script in the main folder calls the functions below.
Coordinates and numerical arrays use SI units unless a variable states otherwise.
"""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

# Equation solved at each harmonic:
#     (mu * K + 1j * omega * rho * M) @ w = b
# K: viscous coupling between nodes; M: fluid inertia; b: uniform forcing.
# w is the response to a unit axial pressure gradient. It is normalized later
# so the integrated velocity delivers the prescribed complex flow coefficient.
# The imaginary part stores timing information, not another velocity direction.


# ==========================================================================
# Boundary nodes
# ==========================================================================
def boundary_nodes(triangles):
    edges = np.sort(
        np.vstack([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]), axis=1
    )
    edges, counts = np.unique(edges, axis=0, return_counts=True)
    if np.any(counts > 2):
        raise ValueError("Non-manifold mesh.")
    return np.unique(edges[counts == 1])


# ==========================================================================
# Refine mesh
# ==========================================================================
def refine_mesh(points, triangles, levels=1):
    """Split each triangle in four; original vertices remain at original indices."""
    if not isinstance(levels, int) or not 0 <= levels <= 4:
        raise ValueError("profile_refinement_levels must be an integer from 0 to 4.")
    points, triangles = np.asarray(points).copy(), np.asarray(triangles).copy()
    for _ in range(levels):
        edges = np.sort(
            np.vstack([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]),
            axis=1,
        )
        unique, inverse = np.unique(edges, axis=0, return_inverse=True)
        midpoints = points[unique].mean(axis=1)
        mids = (inverse + len(points)).reshape(3, -1).T
        a, b, c = triangles.T
        ab, bc, ca = mids.T
        triangles = np.vstack(
            [np.c_[a, ab, ca], np.c_[ab, b, bc], np.c_[ca, bc, c], np.c_[ab, bc, ca]]
        )
        points = np.vstack([points, midpoints])
    return points, triangles


# ==========================================================================
# Assemble matrices
# ==========================================================================
def assemble_matrices(points, triangles):
    """Return stiffness K, consistent mass M, and exact P1 area weights b."""
    points = np.asarray(points, dtype=float)
    triangles = np.asarray(triangles, dtype=np.int64)
    p = points[triangles]
    x, y = p[:, :, 0], p[:, :, 1]
    twice_area = (x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0]) - (x[:, 2] - x[:, 0]) * (
        y[:, 1] - y[:, 0]
    )
    if np.any(np.abs(twice_area) <= 0):
        raise ValueError("Degenerate triangle in FEM mesh.")
    area = np.abs(twice_area) / 2
    gx = np.c_[y[:, 1] - y[:, 2], y[:, 2] - y[:, 0], y[:, 0] - y[:, 1]] / twice_area[:, None]
    gy = np.c_[x[:, 2] - x[:, 1], x[:, 0] - x[:, 2], x[:, 1] - x[:, 0]] / twice_area[:, None]
    k = area[:, None, None] * (
        gx[:, :, None] * gx[:, None, :] + gy[:, :, None] * gy[:, None, :]
    )
    m = area[:, None, None] * (np.ones((3, 3)) + np.eye(3)) / 12
    rows = np.repeat(triangles, 3, axis=1).ravel()
    cols = np.tile(triangles, (1, 3)).ravel()
    shape = (len(points), len(points))
    K = coo_matrix((k.ravel(), (rows, cols)), shape=shape).tocsr()
    M = coo_matrix((m.ravel(), (rows, cols)), shape=shape).tocsr()
    b = np.zeros(len(points))
    np.add.at(b, triangles.ravel(), np.repeat(area / 3, 3))
    return K, M, b


# ==========================================================================
# Solve responses
# ==========================================================================
def solve_responses(points, triangles, frequencies_rad_s, density, viscosity):
    """Return unit-pressure and unit-flow responses (nodes x frequencies).

    Unit-flow responses integrate to 1, including complex phase, using b.
    Actual velocities equal H*Q_hat for a harmonic, or H[:,0]*Q_mean at DC.
    """
    if density <= 0 or viscosity <= 0:
        raise ValueError("Density and viscosity must be positive.")
    K, M, weights = assemble_matrices(points, triangles)
    boundary = boundary_nodes(triangles)
    free = np.setdiff1d(np.arange(len(points)), boundary)
    if not len(free):
        raise ValueError("Mesh has no interior degrees of freedom; refine it.")
    Kf, Mf = K[free][:, free], M[free][:, free]
    w = np.zeros((len(points), len(frequencies_rad_s)), dtype=complex)
    residuals = []
    for j, omega in enumerate(frequencies_rad_s):
        A = (viscosity * Kf + 1j * float(omega) * density * Mf).tocsc()
        w[free, j] = spsolve(A, weights[free])
        residuals.append(
            float(
                np.linalg.norm(A @ w[free, j] - weights[free]) / np.linalg.norm(weights[free])
            )
        )
    unit_pressure_flow = weights @ w
    if not np.isfinite(w).all() or np.any(np.abs(unit_pressure_flow) < 1e-300):
        raise ValueError("Non-finite or zero-flow FEM response.")
    H = w / unit_pressure_flow[None, :]
    return w, H, weights, boundary, np.asarray(residuals)


# ==========================================================================
# Validate circular solver
# ==========================================================================
def validate_circular_solver():
    """Check P1 FEM against circular analytical Womersley at alpha=0,2,6.

    An inscribed 96-sided polygon approximates the circle. Increasing triangle
    refinement tests spatial convergence while the polygon boundary stays fixed.
    """
    from scipy.spatial import Delaunay
    from scipy.special import jv

    points = [[0.0, 0.0]]
    for ring in range(1, 9):
        theta = np.arange(12 * ring) * 2 * np.pi / (12 * ring)
        points.extend(np.c_[ring / 8 * np.cos(theta), ring / 8 * np.sin(theta)])
    points = np.asarray(points)
    triangles = Delaunay(points).simplices
    alphas = np.array([0.0, 2.0, 6.0])
    errors = []
    for level in (0, 1):
        xy, tri = refine_mesh(points, triangles, level)
        w, _, weights, boundary, _ = solve_responses(xy, tri, alphas**2, 1, 1)
        radius = np.linalg.norm(xy, axis=1)
        analytic = np.empty_like(w)
        analytic[:, 0] = (1 - radius**2) / 4
        for j, alpha in enumerate(alphas[1:], start=1):
            k = alpha * np.sqrt(-1j)
            analytic[:, j] = (1 - jv(0, k * radius) / jv(0, k)) / (1j * alpha**2)
        error = np.sqrt(
            np.sum(weights[:, None] * np.abs(w - analytic) ** 2, axis=0)
            / np.sum(weights[:, None] * np.abs(analytic) ** 2, axis=0)
        )
        errors.append(error)
        assert np.max(np.abs(w[boundary])) == 0
    errors = np.array(errors)
    if not (np.all(errors[1] < errors[0]) and np.max(errors[1]) < 0.03):
        raise RuntimeError(f"Circular Womersley validation failed: {errors.tolist()}")
    return {
        "alpha_values": alphas.tolist(),
        "relative_errors_coarse": errors[0].tolist(),
        "relative_errors_refined": errors[1].tolist(),
        "passed": True,
        "note": "Unit-pressure complex velocity; polygon approximates circle; errors include phase.",
    }
