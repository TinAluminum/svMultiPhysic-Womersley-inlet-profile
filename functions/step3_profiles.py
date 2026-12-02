# ==============================================================================
# STEP 3 - SOLVE SPATIAL VELOCITY PROFILES
# ==============================================================================
"""Calculate how the actual inlet cross-section responds at every retained frequency.

INPUTS:  The step-1 geometry and step-2 harmonic NPZ files.
OUTPUTS: output/[3]-solve-profiles/: profile_response.npz, validation and plots.

The numbered script in the main folder calls the functions below.
Coordinates and numerical arrays use SI units unless a variable states otherwise.
"""

from pathlib import Path
import json

import numpy as np

from .common import ROOT, _settings, _sha, _read_surface, _write_report, _figure


def solve_profiles(settings_file=ROOT / "settings.json", output_dir=None):
    """Step 3: steady/harmonic axial velocity on the actual noncircular cap.

    Linear P1 FEM solves a straight, rigid, fully developed Newtonian duct.
    Refined fields are solved first, then sampled on original inlet nodes and
    renormalized using ORIGINAL inlet triangle integration weights. Thus a later
    export can reproduce Q(t) on the actual simulation boundary mesh.
    """
    from .finite_elements import refine_mesh, solve_responses, validate_circular_solver

    # ==========================================================================
    # 1. Load and verify the geometry and harmonic handoffs
    # ==========================================================================
    settings_file, cfg = _settings(settings_file)
    base = settings_file.parent
    geo_file = base / "output/[1]-prepare-inlet/inlet_mesh.npz"
    flow_file = base / "output/[2]-prepare-waveform/flow_harmonics.npz"
    output = Path(output_dir) if output_dir else base / "output/[3]-solve-profiles"
    output.mkdir(parents=True, exist_ok=True)
    with np.load(geo_file, allow_pickle=False) as f:
        geo = {k: f[k].copy() for k in f.files}
    with np.load(flow_file, allow_pickle=False) as f:
        flow = {k: f[k].copy() for k in f.files}
    gm, fm = json.loads(str(geo["metadata_json"])), json.loads(str(flow["metadata_json"]))
    if any(m["settings_sha256"] != _sha(settings_file) for m in (gm, fm)):
        raise ValueError("Settings changed. Rerun steps 1 and 2 before step 3.")
    if fm["geometry_sha256"] != _sha(geo_file):
        raise ValueError("Step 1 changed after step 2. Rerun step 2.")
    if gm["inlet_sha256"] != _sha(base / cfg["inlet_file"]) or fm["flow_sha256"] != _sha(
        base / cfg["flow_file"]
    ):
        raise ValueError("Source inlet/flow changed. Rerun steps 1 and 2.")
    if gm["wall_sha256"] is not None and gm["wall_sha256"] != _sha(base / cfg["wall_file"]):
        raise ValueError("Source wall changed. Rerun steps 1 and 2.")

    # ==========================================================================
    # 2. Verify the FEM solver against circular analytical Womersley flow
    # ==========================================================================
    validation = validate_circular_solver()
    _write_report(output / "circular_validation.json", validation)

    # ==========================================================================
    # 3. Refine the cross-section and solve steady + harmonic responses
    # ==========================================================================
    xy, triangles = geo["points_2d_m"], geo["triangles"]
    levels = cfg.get("profile_refinement_levels", 2)
    refined_xy, refined_tri = refine_mesh(xy, triangles, levels)
    omega = np.r_[0, flow["angular_frequencies_rad_s"]]
    rho, mu = float(flow["density_kg_m3"]), float(flow["dynamic_viscosity_pa_s"])
    w, refined_H, refined_weights, refined_boundary, residuals = solve_responses(
        refined_xy, refined_tri, omega, rho, mu
    )

    # ==========================================================================
    # 4. Return to original nodes and normalize their integrated flow
    # ==========================================================================
    weights = geo["nodal_area_weights_m2"]
    original_sample = refined_H[: len(xy)]
    correction = weights @ original_sample
    H = original_sample / correction[None, :]
    q_coefficients = np.r_[complex(flow["mean_flow_m3_s"]), flow["flow_coefficients_m3_s"]]
    actual_velocity = H * q_coefficients[None, :]
    flow_error = np.max(np.abs(weights @ H - 1))
    wall_velocity = np.max(np.abs(actual_velocity[geo["boundary_nodes"]]))

    # ==========================================================================
    # 5. Check the combined flow at every output time
    # ==========================================================================
    check_times = flow["output_times_s"]
    check_exponential = np.exp(1j * np.outer(omega[1:], check_times))
    velocity_frames = actual_velocity[:, 0].real[:, None] + np.real(
        actual_velocity[:, 1:] @ check_exponential
    )
    requested_flow = q_coefficients[0].real + np.real(q_coefficients[1:] @ check_exponential)
    time_flow_error = float(np.max(np.abs(weights @ velocity_frames - requested_flow)))
    if flow_error > 1e-10 or wall_velocity > 1e-12 or np.max(residuals) > 1e-8:
        raise RuntimeError("FEM residual, wall velocity, or flow normalization check failed.")

    # Compare the final mesh with one coarser level at DC, first, last harmonic.

    # ==========================================================================
    # 6. Compare with a coarser mesh
    # ==========================================================================
    selected = np.unique([0, 1, len(omega) - 1])
    convergence = None
    if levels > 0:
        coarse_xy, coarse_tri = refine_mesh(xy, triangles, levels - 1)
        _, coarse_H, _, _, _ = solve_responses(coarse_xy, coarse_tri, omega[selected], rho, mu)
        coarse_H = coarse_H[: len(xy)]
        coarse_H /= (weights @ coarse_H)[None, :]
        differences = np.sqrt(
            np.sum(weights[:, None] * np.abs(coarse_H - H[:, selected]) ** 2, axis=0)
            / np.sum(weights[:, None] * np.abs(H[:, selected]) ** 2, axis=0)
        )
        convergence = {
            "harmonic_indices": selected.tolist(),
            "relative_change_on_original_nodes": differences.tolist(),
            "coarse_level": levels - 1,
            "fine_level": levels,
        }

    # ==========================================================================
    # 7. Save frequency-domain velocities and numerical checks
    # ==========================================================================
    report = {
        "schema_version": 1,
        "stage": "solve_profiles",
        "settings_sha256": _sha(settings_file),
        "geometry_sha256": _sha(geo_file),
        "waveform_sha256": _sha(flow_file),
        "equation": "(mu*K + i*omega*rho*M) w = b; perimeter w=0; exp(+i*omega*t)",
        "method": "Linear triangular FEM, consistent mass, sparse complex direct solve",
        "assumptions": "Straight rigid duct; fully developed, laminar, Newtonian, periodic state",
        "original_nodes": len(xy),
        "original_triangles": len(triangles),
        "solver_nodes": len(refined_xy),
        "solver_triangles": len(refined_tri),
        "refinement_levels": levels,
        "density_kg_m3": rho,
        "dynamic_viscosity_pa_s": mu,
        "harmonic_frequencies_hz": (omega / (2 * np.pi)).tolist(),
        "max_linear_relative_residual": float(np.max(residuals)),
        "max_unit_flow_integral_error": float(flow_error),
        "max_wall_velocity_m_s": float(wall_velocity),
        "max_time_series_flow_error_m3_s": time_flow_error,
        "max_original_mesh_flux_correction_deviation": float(np.max(np.abs(correction - 1))),
        "mesh_refinement_comparison": convergence,
        "circular_validation_passed": validation["passed"],
        "array_convention": "original mesh: velocity(t)=steady_velocity_m_s + real(harmonic_velocity_m_s @ exp(i*omega*t))",
        "note": "Unit-flow response H [1/m^2] includes phase relative to Q. Original-node responses are flux-corrected; refined responses integrate on the refined mesh. Alpha is only an area-equivalent diagnostic.",
    }
    target = output / "profile_response.npz"
    np.savez_compressed(
        target,
        points_2d_m=xy,
        points_3d_m=geo["points_3d_m"],
        points_3d_original=geo["points_3d_original"],
        triangles=triangles,
        global_node_ids=geo["global_node_ids"],
        boundary_nodes=geo["boundary_nodes"],
        nodal_area_weights_m2=weights,
        inward_normal=geo["inward_normal"],
        plane_basis=geo["plane_basis"],
        origin_m=geo["origin_m"],
        steady_velocity_m_s=actual_velocity[:, 0].real,
        harmonic_velocity_m_s=actual_velocity[:, 1:],
        steady_response_per_unit_flow_m2=H[:, 0].real,
        harmonic_response_per_unit_flow_m2=H[:, 1:],
        angular_frequencies_rad_s=omega[1:],
        mean_flow_m3_s=flow["mean_flow_m3_s"],
        flow_coefficients_m3_s=flow["flow_coefficients_m3_s"],
        output_times_s=flow["output_times_s"],
        period_s=flow["period_s"],
        refined_points_2d_m=refined_xy,
        refined_triangles=refined_tri,
        refined_boundary_nodes=refined_boundary,
        refined_unit_pressure_response=w,
        refined_response_per_unit_flow_m2=refined_H,
        refined_area_weights_m2=refined_weights,
        original_mesh_flux_correction=correction,
        metadata_json=np.array(json.dumps(report)),
    )
    _write_report(output / "summary.json", report)

    # ==========================================================================
    # 8. Plot steady and selected harmonic amplitude/phase fields
    # ==========================================================================
    plt = _figure()
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), constrained_layout=True)
    coords = xy * 1000

    def field(ax, values, title, label, phase=False):
        if phase:
            # Cell phases avoid interpolating angles across the +/-180 degree seam.
            values = np.angle(values[triangles].mean(axis=1), deg=True)
            artist = ax.tripcolor(
                coords[:, 0],
                coords[:, 1],
                triangles,
                facecolors=values,
                cmap="RdBu_r",
                vmin=-phase_limit,
                vmax=phase_limit,
            )
        else:
            artist = ax.tripcolor(
                coords[:, 0], coords[:, 1], triangles, values, shading="gouraud"
            )
        ax.set(aspect="equal", xlabel="Inlet x (mm)", ylabel="Inlet y (mm)")
        ax.set_title(title, fontsize=11)
        fig.colorbar(artist, ax=ax, label=label, shrink=0.8)

    field(axes[0, 0], actual_velocity[:, 0].real * 100, "Steady velocity", "cm/s")
    axes[1, 0].triplot(coords[:, 0], coords[:, 1], triangles, lw=0.4, color="0.65")
    bn = geo["boundary_nodes"]
    axes[1, 0].scatter(coords[bn, 0], coords[bn, 1], s=12, color="tab:orange")
    axes[1, 0].set(
        aspect="equal",
        xlabel="Inlet x (mm)",
        ylabel="Inlet y (mm)",
        title="Original cap: no-slip perimeter",
    )
    phase_limit = max(1.0, float(np.max(np.abs(np.angle(H[:, [1, -1]], deg=True)))))
    for column, j in enumerate([1, len(omega) - 1], start=1):
        field(
            axes[0, column],
            np.abs(actual_velocity[:, j]) * 100,
            f"Harmonic {j}: {omega[j]/(2*np.pi):.2f} Hz",
            "Peak amplitude (cm/s)",
        )
        field(
            axes[1, column],
            H[:, j],
            f"Harmonic {j}: phase relative to Q",
            "Degrees",
            phase=True,
        )
    fig.suptitle("Step 3: steady and frequency-domain inlet profiles")
    fig.savefig(output / "profile_check.png", dpi=160)
    plt.close(fig)
    return target
