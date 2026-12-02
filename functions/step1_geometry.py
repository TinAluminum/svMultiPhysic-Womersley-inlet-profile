# ==============================================================================
# STEP 1 - PREPARE INLET GEOMETRY
# ==============================================================================
"""Flatten the inlet cap, identify its wall perimeter and preserve solver node IDs.

INPUTS:  settings.json and input/mesh-surfaces/*.vtp.
OUTPUTS: output/[1]-prepare-inlet/: inlet_mesh.npz, summary.json, inlet_mesh_check.png.

The numbered script in the main folder calls the functions below.
Coordinates and numerical arrays use SI units unless a variable states otherwise.
"""

from pathlib import Path
import json

import numpy as np

from .common import ROOT, _settings, _sha, _read_surface, _write_report, _figure


def prepare_inlet_mesh(settings_file=ROOT / "settings.json", output_dir=None):
    """Flatten a planar triangulated cap; save geometry, IDs and QC figure.

    Returns the path to inlet_mesh.npz. No source mesh is overwritten.
    Inward orientation is inferred from nearby wall nodes unless overridden.
    An ambiguous orientation or a significantly nonplanar cap is rejected.
    """
    from vtkmodules.util.numpy_support import vtk_to_numpy

    # ==========================================================================
    # 1. Read settings, source mesh and original node IDs
    # ==========================================================================
    settings_file, cfg = _settings(settings_file)
    base = settings_file.parent
    output = Path(output_dir) if output_dir else base / "output" / "[1]-prepare-inlet"
    output.mkdir(parents=True, exist_ok=True)
    scales = {"m": 1.0, "cm": 0.01, "mm": 0.001}
    if cfg["mesh_length_unit"] not in scales:
        raise ValueError("mesh_length_unit must be m, cm or mm.")
    scale = scales[cfg["mesh_length_unit"]]
    source = (base / cfg["inlet_file"]).resolve()
    mesh, original = _read_surface(source)
    xyz = original * scale
    id_array = mesh.GetPointData().GetArray("GlobalNodeID")
    if id_array is None:
        raise ValueError("The inlet must contain GlobalNodeID for solver mapping.")
    raw_ids = vtk_to_numpy(id_array).reshape(-1)
    if (
        not np.isfinite(raw_ids).all()
        or np.any(raw_ids < 1)
        or np.any(raw_ids != np.floor(raw_ids))
    ):
        raise ValueError("GlobalNodeID must contain positive integer IDs.")
    ids = raw_ids.astype(np.int64)
    if len(np.unique(ids)) != len(xyz):
        raise ValueError("Duplicate GlobalNodeID values.")
    if len(np.unique(xyz, axis=0)) != len(xyz):
        raise ValueError("Duplicate inlet coordinates; inspect cap topology first.")

    # ==========================================================================
    # 2. Read triangle connectivity and calculate inlet area
    # ==========================================================================
    triangles = []
    for i in range(mesh.GetNumberOfCells()):
        cell = mesh.GetCell(i)
        if cell.GetCellType() != 5:  # VTK_TRIANGLE
            raise ValueError("The cap must contain only triangles; no silent remeshing.")
        triangles.append([cell.GetPointId(j) for j in range(3)])
    triangles = np.asarray(triangles, dtype=np.int64)
    if len(np.unique(triangles)) != len(xyz):
        raise ValueError("Some inlet nodes are unused by triangles.")
    area_vectors = (
        np.cross(
            xyz[triangles[:, 1]] - xyz[triangles[:, 0]],
            xyz[triangles[:, 2]] - xyz[triangles[:, 0]],
        )
        / 2
    )
    area3d = np.linalg.norm(area_vectors, axis=1)
    if np.any(area3d <= 0):
        raise ValueError("Degenerate inlet triangles.")

    # ==========================================================================
    # 3. Find the best-fit plane and reject a significantly curved cap
    # ==========================================================================
    center = np.average(xyz[triangles].mean(axis=1), axis=0, weights=area3d)
    _, sv, axes = np.linalg.svd(xyz - center, full_matrices=False)
    if sv[1] <= sv[0] * 1e-12:
        raise ValueError("Inlet points do not span a plane.")
    normal = axes[-1].copy()
    deviation = np.abs((xyz - center) @ normal)
    length = np.linalg.norm(np.ptp(xyz, axis=0))
    tolerance = cfg["planarity_relative_tolerance"] * length
    if deviation.max() > tolerance:
        raise ValueError(f"Cap is too nonplanar: {deviation.max():.3g} m > {tolerance:.3g} m.")

    # ==========================================================================
    # 4. Orient the normal INTO the vessel
    # ==========================================================================
    override = cfg.get("inward_normal_override")
    wall_sha = None
    if override is not None:
        inward = np.asarray(override, dtype=float)
        if inward.shape != (3,) or not np.isfinite(inward).all() or np.linalg.norm(inward) == 0:
            raise ValueError("inward_normal_override must be a nonzero finite 3-vector.")
        inward /= np.linalg.norm(inward)
        if abs(inward @ normal) < 0.99:
            raise ValueError("Override is not perpendicular to the inlet.")
        normal *= np.sign(inward @ normal)
        orientation_method = "user-specified inward normal"
    else:
        wall_path = (base / cfg["wall_file"]).resolve()
        _, wall_xyz = _read_surface(wall_path)
        wall_sha = _sha(wall_path)
        relative = wall_xyz * scale - center
        signed = relative @ normal
        equivalent_radius = np.sqrt(area3d.sum() / np.pi)
        nearby = (np.linalg.norm(relative, axis=1) < 3 * equivalent_radius) & (
            np.abs(signed) > max(2 * deviation.max(), equivalent_radius * 1e-4)
        )
        signed = signed[nearby]
        if len(signed) < 3:
            raise ValueError(
                "Not enough nearby wall nodes to infer inward normal; set override."
            )
        positive_fraction = np.mean(signed > 0)
        if max(positive_fraction, 1 - positive_fraction) < 0.9:
            raise ValueError("Wall lies on both sides of cap; set inward_normal_override.")
        normal *= 1 if positive_fraction > 0.5 else -1
        orientation_method = "toward side containing >=90% of nearby off-plane wall nodes"

    # ==========================================================================
    # 5. Project into 2D and orient every triangle consistently
    # ==========================================================================
    e1 = axes[0].copy()
    e2 = np.cross(normal, e1)
    basis = np.column_stack([e1, e2])
    xy = (xyz - center) @ basis
    a = xy[triangles[:, 1]] - xy[triangles[:, 0]]
    b = xy[triangles[:, 2]] - xy[triangles[:, 0]]
    signed_area = (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) / 2
    if np.any(np.abs(signed_area) < length**2 * 1e-14):
        raise ValueError("Degenerate projected triangle.")
    flip = signed_area < 0
    triangles[flip] = triangles[flip][:, [0, 2, 1]]
    areas = np.abs(signed_area)

    # ==========================================================================
    # 6. Find the perimeter from edges belonging to only one triangle
    # ==========================================================================
    edges = np.sort(
        np.vstack([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]), axis=1
    )
    unique_edges, counts = np.unique(edges, axis=0, return_counts=True)
    if np.any(counts > 2):
        raise ValueError("Non-manifold inlet mesh.")
    boundary_edges = unique_edges[counts == 1]
    boundary_nodes = np.unique(boundary_edges)
    if not len(boundary_nodes):
        raise ValueError("No inlet perimeter found.")
    if np.any(np.bincount(boundary_edges.ravel(), minlength=len(xyz))[boundary_nodes] != 2):
        raise ValueError("Perimeter is not a collection of closed loops.")
    # Verify that every node belongs to one connected cap.
    neighbours = [set() for _ in xyz]
    for i, j in unique_edges:
        neighbours[i].add(j)
        neighbours[j].add(i)
    reached, stack = {0}, [0]
    while stack:
        for j in neighbours[stack.pop()]:
            if j not in reached:
                reached.add(j)
                stack.append(j)
    if len(reached) != len(xyz):
        raise ValueError("The cap has disconnected components.")

    # ==========================================================================
    # 7. Calculate integration weights and save the step-1 handoff
    # ==========================================================================
    boundary_mask = np.zeros(len(xyz), dtype=bool)
    boundary_mask[boundary_nodes] = True
    nodal_area = np.zeros(len(xyz))
    np.add.at(nodal_area, triangles.ravel(), np.repeat(areas / 3, 3))
    report = {
        "schema_version": 1,
        "stage": "prepare_inlet",
        "settings_sha256": _sha(settings_file),
        "inlet_source": str(source),
        "inlet_sha256": _sha(source),
        "wall_sha256": wall_sha,
        "mesh_length_unit": cfg["mesh_length_unit"],
        "length_scale_to_m": scale,
        "points": len(xyz),
        "triangles": len(triangles),
        "boundary_nodes": len(boundary_nodes),
        "area_m2": float(areas.sum()),
        "equivalent_radius_m": float(np.sqrt(areas.sum() / np.pi)),
        "max_planarity_error_m": float(deviation.max()),
        "inward_normal": normal.tolist(),
        "orientation_method": orientation_method,
        "note": "Equivalent radius is a reporting convention, not a circular mapping of this inlet.",
    }
    target = output / "inlet_mesh.npz"
    np.savez_compressed(
        target,
        points_3d_original=original,
        points_3d_m=xyz,
        points_2d_m=xy,
        triangles=triangles,
        global_node_ids=ids,
        boundary_edges=boundary_edges,
        boundary_nodes=boundary_nodes,
        boundary_mask=boundary_mask,
        triangle_area_m2=areas,
        nodal_area_weights_m2=nodal_area,
        origin_m=center,
        plane_basis=basis,
        inward_normal=normal,
        metadata_json=np.array(json.dumps(report)),
    )
    _write_report(output / "summary.json", report)

    # ==========================================================================
    # 8. Save the mesh-check plot
    # ==========================================================================
    plt = _figure()
    fig, ax = plt.subplots(figsize=(7, 6), constrained_layout=True)
    ax.triplot(xy[:, 0] * 1000, xy[:, 1] * 1000, triangles, color="0.6", lw=0.6)
    ax.scatter(
        xy[~boundary_mask, 0] * 1000, xy[~boundary_mask, 1] * 1000, s=9, label="Interior nodes"
    )
    ax.scatter(
        xy[boundary_mask, 0] * 1000,
        xy[boundary_mask, 1] * 1000,
        s=22,
        color="tab:orange",
        label="Boundary: future no-slip nodes",
    )
    ax.set(
        aspect="equal",
        xlabel="Inlet-plane x (mm)",
        ylabel="Inlet-plane y (mm)",
        title=f"Prepared inlet: {len(xyz)} nodes, {len(triangles)} triangles",
    )
    ax.legend(loc="best", fontsize=8)
    fig.savefig(output / "inlet_mesh_check.png", dpi=160)
    plt.close(fig)
    return target
