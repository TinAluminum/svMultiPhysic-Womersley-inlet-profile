# ============================================================================
# OPTIONAL VIEWER - Plot the original inlet surface
# ============================================================================
"""Plot a SimVascular inlet cap without changing its mesh or node IDs.

Examples (from this folder)::

    from plot_inlet import plot_inlet
    mesh, plotter = plot_inlet()
    mesh, plotter = plot_inlet("input/mesh-surfaces/C_ICA_UPost_in.vtp")

Coordinates remain in the source file's units; no solver mesh scaling is applied.
"""

from pathlib import Path

import numpy as np
import pyvista as pv

DEFAULT_INLET = (
    Path(__file__).resolve().parent / "input" / "mesh-surfaces" / "C_ICA_UPost_in.vtp"
)


def plot_inlet(
    inlet_file: str | Path = DEFAULT_INLET,
    *,
    show_edges: bool = True,
    show: bool = True,
    off_screen: bool = False,
) -> tuple[pv.PolyData, pv.Plotter]:
    """Read a .vtp inlet and show a rotatable, initially face-on mesh plot.

    Parameters
    ----------
    inlet_file : str or pathlib.Path
        Inlet-cap VTP file. Defaults to this folder's C_ICA_UPost_in.vtp.
        Explicit relative paths are relative to the current working directory.
    show_edges : bool
        Draw the mesh elements as well as the inlet perimeter.
    show : bool
        Open the plot window. Use False to customize the plot before displaying.
    off_screen : bool
        Render without a window, for screenshots or automated checks.

    Returns
    -------
    mesh : pyvista.PolyData
        Original inlet geometry and point arrays, including GlobalNodeID if present.
    plotter : pyvista.Plotter
        Plot window; with show=False it can be customized and shown later.
        Close it with plotter.close() when finished.
    """

    # ==========================================================================
    # 1. Read and validate the source surface
    # ==========================================================================
    path = Path(inlet_file).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Inlet file does not exist: {path}")
    if path.suffix.lower() != ".vtp":
        raise ValueError("Choose the inlet surface .vtp file, not the volume .vtu mesh.")

    mesh = pv.read(path)
    if not isinstance(mesh, pv.PolyData) or mesh.n_points < 3 or mesh.n_cells == 0:
        raise ValueError(f"No usable inlet surface was found in {path}")

    # ==========================================================================
    # 2. Choose a face-on view using the best-fit plane
    # ==========================================================================
    points = np.asarray(mesh.points, dtype=float)
    if not np.isfinite(points).all():
        raise ValueError("The inlet contains non-finite coordinates.")
    center = points.mean(axis=0)
    _, singular_values, directions = np.linalg.svd(points - center, full_matrices=False)
    if singular_values[1] <= singular_values[0] * 1e-12:
        raise ValueError("The inlet points do not span a surface.")

    # The least-varying direction is perpendicular to the best-fit inlet plane.
    # This is a viewing direction only, not a physical inward-flow normal.
    normal = directions[-1].copy()
    if normal[np.argmax(np.abs(normal))] < 0:
        normal *= -1

    # ==========================================================================
    # 3. Draw the mesh and highlight its perimeter
    # ==========================================================================
    plotter = pv.Plotter(off_screen=off_screen, window_size=(950, 750))
    plotter.set_background("#20242b")
    plotter.add_mesh(
        mesh,
        color="#68c7e8",
        show_edges=show_edges,
        edge_color="#253641",
        lighting=False,
    )
    boundary = mesh.extract_feature_edges(
        boundary_edges=True,
        feature_edges=False,
        manifold_edges=False,
        non_manifold_edges=False,
    )
    if boundary.n_cells:
        plotter.add_mesh(boundary, color="#ffc56b", line_width=4, lighting=False)

    plotter.add_text(
        f"{path.name}\n{mesh.n_points} points | {mesh.n_cells} cells"
        "\nCoordinates in original mesh units",
        font_size=12,
        color="white",
    )
    plotter.add_axes()
    plotter.view_vector(normal, viewup=directions[1])
    plotter.enable_parallel_projection()
    plotter.reset_camera()

    # ==========================================================================
    # 4. Display the window and return reusable objects
    # ==========================================================================
    if show:
        plotter.show(auto_close=False)
    return mesh, plotter


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inlet_file", nargs="?", type=Path, default=DEFAULT_INLET)
    args = parser.parse_args()
    _, window = plot_inlet(args.inlet_file)
    window.close()
