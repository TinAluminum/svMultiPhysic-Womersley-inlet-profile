# ==============================================================================
# STEP 4 - COMBINE HARMONICS OVER TIME
# ==============================================================================
"""Add the mean and harmonic profiles to build the changing inlet velocity.

INPUTS:  The step-3 profile response and upstream provenance.
OUTPUTS: output/[4]-generate-velocity/: velocity histories, animation, plots and CSVs.

The numbered script in the main folder calls the functions below.
Coordinates and numerical arrays use SI units unless a variable states otherwise.
"""

from pathlib import Path
import json

import numpy as np

from .common import ROOT, _settings, _sha, _figure, _write_report


# ==========================================================================
# Generate velocity
# ==========================================================================
def generate_velocity(settings_file=ROOT / "settings.json", output_dir=None):
    """Return inlet_velocity.npz; also save flow/node checks and an offline HTML.

    Scalar and vector velocity arrays are (time, original_node[, component]).
    Velocities and coordinates are SI; inward normal defines positive velocity.
    No extra scaling is applied here: original-mesh flux was fixed in step 3.
    """

    # ==========================================================================
    # 1. Load saved responses and check input fingerprints
    # ==========================================================================
    settings_file, cfg = _settings(settings_file)
    base = settings_file.parent
    profile_file = base / "output/[3]-solve-profiles/profile_response.npz"
    flow_file = base / "output/[2]-prepare-waveform/flow_harmonics.npz"
    geo_file = base / "output/[1]-prepare-inlet/inlet_mesh.npz"
    with np.load(profile_file, allow_pickle=False) as f:
        p = {key: f[key].copy() for key in f.files}
    with np.load(flow_file, allow_pickle=False) as f:
        flow = {key: f[key].copy() for key in f.files}
    with np.load(geo_file, allow_pickle=False) as f:
        geo = {key: f[key].copy() for key in f.files}
    metadata = json.loads(str(p["metadata_json"]))
    gm, fm = json.loads(str(geo["metadata_json"])), json.loads(str(flow["metadata_json"]))
    if any(m["settings_sha256"] != _sha(settings_file) for m in (metadata, gm, fm)):
        raise ValueError("Settings changed: rerun steps 1, 2 and 3.")
    if metadata["geometry_sha256"] != _sha(geo_file) or metadata["waveform_sha256"] != _sha(
        flow_file
    ):
        raise ValueError("Upstream output changed: rerun step 3.")
    if gm["inlet_sha256"] != _sha(base / cfg["inlet_file"]) or fm["flow_sha256"] != _sha(
        base / cfg["flow_file"]
    ):
        raise ValueError("Source inlet/flow changed: rerun steps 1, 2 and 3.")
    if gm["wall_sha256"] is not None and gm["wall_sha256"] != _sha(base / cfg["wall_file"]):
        raise ValueError("Source wall changed: rerun steps 1, 2 and 3.")

    # ==========================================================================
    # 2. Combine complex harmonics and construct 3D velocity vectors
    # ==========================================================================
    times = p["output_times_s"]
    omega = p["angular_frequencies_rad_s"]
    exponent = np.exp(1j * np.outer(omega, times))
    scalar = (
        p["steady_velocity_m_s"][:, None] + np.real(p["harmonic_velocity_m_s"] @ exponent)
    ).T
    vector = scalar[:, :, None] * p["inward_normal"][None, None, :]
    integrated = scalar @ p["nodal_area_weights_m2"]
    reconstructed = float(p["mean_flow_m3_s"]) + np.real(p["flow_coefficients_m3_s"] @ exponent)
    input_interpolated = np.interp(times, flow["time_input_s"], flow["flow_input_inward_m3_s"])
    boundary = p["boundary_nodes"]
    error = integrated - reconstructed
    periodic_error = np.max(np.abs(scalar[-1] - scalar[0]))
    wall_error = np.max(np.abs(scalar[:, boundary]))
    if (
        not np.isfinite(vector).all()
        or np.max(np.abs(error)) > 1e-10 * max(np.max(np.abs(reconstructed)), 1e-20)
        or periodic_error > 1e-10 * max(np.max(np.abs(scalar)), 1e-20)
        or wall_error > 1e-12
    ):
        raise RuntimeError("Reconstructed velocity failed flow, periodicity or wall checks.")

    # ==========================================================================
    # 3. Choose representative nodes for checking local velocities
    # ==========================================================================
    xy, triangles = p["points_2d_m"], p["triangles"]
    # Representative nodes are reproducible and identified by original solver IDs.
    # Distance is to boundary LINE SEGMENTS, not just to perimeter vertices.
    edges = geo["boundary_edges"]
    a = xy[edges[:, 0]]
    d = xy[edges[:, 1]] - a
    delta = xy[:, None, :] - a[None, :, :]
    fraction = np.clip(np.sum(delta * d[None, :, :], axis=2) / np.sum(d * d, axis=1), 0, 1)
    distance = np.min(
        np.linalg.norm(delta - fraction[:, :, None] * d[None, :, :], axis=2), axis=1
    )
    interior = np.setdiff1d(np.arange(len(xy)), boundary)
    core_node = int(interior[np.argmax(distance[interior])])
    near_wall_node = int(interior[np.argmin(distance[interior])])
    wall_node = int(boundary[np.argmax(xy[boundary, 0])])
    selected = np.array([core_node, near_wall_node, wall_node])
    labels = [
        "Core: farthest from perimeter",
        "Interior: nearest to perimeter",
        "Wall: zero velocity",
    ]

    # ==========================================================================
    # 4. Save the step-4 handoff, numerical checks and plots
    # ==========================================================================
    output = Path(output_dir) if output_dir else base / "output/[4]-generate-velocity"
    output.mkdir(parents=True, exist_ok=True)
    report = {
        "schema_version": 1,
        "stage": "generate_velocity",
        "settings_sha256": _sha(settings_file),
        "profile_sha256": _sha(profile_file),
        "waveform_sha256": _sha(flow_file),
        "period_s": float(p["period_s"]),
        "time_samples": len(times),
        "inlet_nodes": len(xy),
        "velocity_array_order": "time, original_node, xyz_component; SI m/s",
        "max_flow_error_vs_fourier_m3_s": float(np.max(np.abs(error))),
        "max_flow_error_vs_original_ml_s": float(
            np.max(np.abs(integrated - input_interpolated)) * 1e6
        ),
        "flow_rmse_vs_original_ml_s": float(
            np.sqrt(np.mean((integrated - input_interpolated) ** 2)) * 1e6
        ),
        "max_periodicity_error_m_s": float(periodic_error),
        "max_wall_velocity_m_s": float(wall_error),
        "min_axial_velocity_m_s": float(scalar.min()),
        "max_axial_velocity_m_s": float(scalar.max()),
        "fraction_interior_node_times_reversed": float(np.mean(scalar[:, interior] < 0)),
        "selected_nodes": [
            {
                "label": label,
                "array_index": int(n),
                "GlobalNodeID": int(p["global_node_ids"][n]),
                "distance_to_perimeter_mm": float(distance[n] * 1000),
            }
            for n, label in zip(selected, labels)
        ],
        "note": "Input-versus-result difference includes step-2 Fourier truncation; result must match the Fourier waveform, not every raw sample. Surface height in the animation represents velocity, not wall motion. Display playback is slowed for inspection.",
    }
    target = output / "inlet_velocity.npz"
    np.savez_compressed(
        target,
        times_s=times,
        axial_velocity_m_s=scalar,
        velocity_m_s=vector,
        points_3d_original=p["points_3d_original"],
        points_3d_m=p["points_3d_m"],
        points_2d_m=xy,
        triangles=triangles,
        global_node_ids=p["global_node_ids"],
        inward_normal=p["inward_normal"],
        boundary_nodes=boundary,
        nodal_area_weights_m2=p["nodal_area_weights_m2"],
        integrated_flow_m3_s=integrated,
        reconstructed_flow_m3_s=reconstructed,
        input_flow_interpolated_m3_s=input_interpolated,
        period_s=p["period_s"],
        selected_node_indices=selected,
        metadata_json=np.array(json.dumps(report)),
    )
    _write_report(output / "summary.json", report)
    np.savetxt(
        output / "flow_check.csv",
        np.c_[
            times, input_interpolated * 1e6, reconstructed * 1e6, integrated * 1e6, error * 1e6
        ],
        delimiter=",",
        comments="",
        header="time_s,input_inward_ml_s,fourier_inward_ml_s,integrated_velocity_ml_s,integration_error_ml_s",
    )
    np.savetxt(
        output / "point_velocities.csv",
        np.c_[times, scalar[:, selected] * 100],
        delimiter=",",
        comments="",
        header="time_s,"
        + ",".join(f"node_{int(p['global_node_ids'][n])}_cm_s" for n in selected),
    )
    _check_plots(
        output,
        p,
        flow,
        times,
        scalar,
        integrated,
        reconstructed,
        input_interpolated,
        selected,
        labels,
    )
    _animation(output / "inlet_animation.html", p, flow, times, scalar, reconstructed)
    return target


# ==========================================================================
# Check plots
# ==========================================================================
def _check_plots(
    output, p, flow, times, scalar, integrated, reconstructed, input_q, selected, labels
):
    plt = _figure()
    fig, (ax, err_ax) = plt.subplots(
        2,
        1,
        figsize=(9, 6),
        sharex=True,
        constrained_layout=True,
        gridspec_kw={"height_ratios": [2, 1]},
    )
    ax.plot(
        flow["time_input_s"],
        flow["flow_input_inward_m3_s"] * 1e6,
        color="0.6",
        label="Original input",
    )
    ax.plot(times, reconstructed * 1e6, color="tab:blue", label="Fourier target")
    ax.plot(
        times, integrated * 1e6, "--", color="tab:orange", label="Integrated combined velocity"
    )
    ax.set(ylabel="Inward flow (mL/s)", title="Combined velocity reproduces the Fourier target")
    ax.legend(fontsize=9)
    err_ax.plot(
        times, (integrated - reconstructed) * 1e6, label="Integration minus Fourier target"
    )
    err_ax.plot(
        times,
        (reconstructed - input_q) * 1e6,
        color="0.5",
        label="Fourier fit minus original input",
    )
    err_ax.set(xlabel="Time (s)", ylabel="Flow difference (mL/s)")
    err_ax.legend(fontsize=8)
    for a in (ax, err_ax):
        a.grid(alpha=0.2)
    fig.savefig(output / "combined_flow_check.png", dpi=160)
    plt.close(fig)

    xy, tri = p["points_2d_m"] * 1000, p["triangles"]
    fig, (map_ax, trace_ax) = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    map_ax.triplot(xy[:, 0], xy[:, 1], tri, color="0.7", lw=0.5)
    for n, label, color in zip(selected, labels, ["tab:blue", "tab:orange", "tab:green"]):
        node_id = int(p["global_node_ids"][n])
        map_ax.scatter(*xy[n], s=45, color=color)
        map_ax.annotate(str(node_id), xy[n], xytext=(5, 5), textcoords="offset points")
        trace_ax.plot(times, scalar[:, n] * 100, color=color, label=f"{label} (ID {node_id})")
    map_ax.set(
        aspect="equal",
        xlabel="Inlet x (mm)",
        ylabel="Inlet y (mm)",
        title="Selected original mesh nodes",
    )
    trace_ax.set(
        xlabel="Time (s)",
        ylabel="Axial velocity (cm/s)",
        title="Combined local velocity histories",
    )
    trace_ax.grid(alpha=0.2)
    trace_ax.legend(fontsize=8)
    fig.savefig(output / "point_velocity_check.png", dpi=160)
    plt.close(fig)

    # Snapshots at extrema/zero-slope transition phases of the FIRST harmonic.
    # These labels are cycle positions, not claimed whole-waveform peak times.
    indices = np.round(np.array([0, 0.25, 0.5, 0.75]) * (len(times) - 1)).astype(int)
    fig, axs = plt.subplots(1, 4, figsize=(14, 3.7), constrained_layout=True)
    low, high = float(scalar.min() * 100), float(scalar.max() * 100)
    for ax, k in zip(axs, indices):
        im = ax.tripcolor(
            xy[:, 0],
            xy[:, 1],
            tri,
            scalar[k] * 100,
            shading="gouraud",
            vmin=low,
            vmax=high,
            cmap="viridis",
        )
        ax.set(
            aspect="equal",
            xlabel="Inlet x (mm)",
            ylabel="Inlet y (mm)",
            title=f"t = {times[k]:.3f} s",
        )
    fig.colorbar(im, ax=list(axs), label="Signed axial velocity (cm/s)", shrink=0.8)
    fig.suptitle("Combined profile: one fixed colour scale across all times")
    fig.savefig(output / "profile_snapshots.png", dpi=160)
    plt.close(fig)


# ==========================================================================
# Animation
# ==========================================================================
def _animation(path, p, flow, times, scalar, reconstructed):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    xy = p["points_2d_m"] * 1000
    tri = p["triangles"]
    speed = scalar * 100
    low, high = float(speed.min()), float(speed.max())
    span = max(high - low, 1e-6)
    if high == low:
        low, high = low - span, high + span
    fig = make_subplots(
        rows=1,
        cols=2,
        specs=[[{"type": "scene"}, {"type": "xy"}]],
        column_widths=[0.55, 0.45],
        horizontal_spacing=0.12,
        subplot_titles=(
            "Velocity surface (height is speed, not wall motion)",
            "Inlet flow waveform",
        ),
    )
    fig.add_trace(
        go.Mesh3d(
            x=xy[:, 0].tolist(),
            y=xy[:, 1].tolist(),
            z=speed[0].tolist(),
            i=tri[:, 0].tolist(),
            j=tri[:, 1].tolist(),
            k=tri[:, 2].tolist(),
            intensity=speed[0].tolist(),
            intensitymode="vertex",
            colorscale="Viridis",
            cmin=low,
            cmax=high,
            colorbar=dict(title="cm/s", x=0.49, len=0.65, thickness=13),
            customdata=p["global_node_ids"].tolist(),
            hovertemplate="Node %{customdata}<br>x=%{x:.3f} mm<br>y=%{y:.3f} mm<br>u=%{z:.3f} cm/s<extra></extra>",
            name="Inlet velocity",
            showscale=True,
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=flow["time_input_s"].tolist(),
            y=(flow["flow_input_inward_m3_s"] * 1e6).tolist(),
            name="Original input",
            line=dict(color="#aaaaaa"),
        ),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Scatter(
            x=times.tolist(),
            y=(reconstructed * 1e6).tolist(),
            name="Combined / Fourier flow",
            line=dict(color="#5cb9ff", width=2),
        ),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Scatter(
            x=[float(times[0])],
            y=[float(reconstructed[0] * 1e6)],
            mode="markers",
            marker=dict(color="#ffad60", size=11),
            name="Current time",
        ),
        row=1,
        col=2,
    )
    qlow, qhigh = float(
        min(reconstructed.min(), flow["flow_input_inward_m3_s"].min()) * 1e6
    ), float(max(reconstructed.max(), flow["flow_input_inward_m3_s"].max()) * 1e6)
    pad = max(0.1 * (qhigh - qlow), 0.1)
    fig.add_trace(
        go.Scatter(
            x=[0, 0],
            y=[qlow - pad, qhigh + pad],
            mode="lines",
            showlegend=False,
            line=dict(color="#aaaaaa", dash="dash"),
            hoverinfo="skip",
        ),
        row=1,
        col=2,
    )

    # ==========================================================================
    # Animation frames: move velocity surface and time marker together
    # ==========================================================================
    frames = []
    for k, t in enumerate(times):
        frames.append(
            go.Frame(
                name=str(k),
                traces=[0, 3, 4],
                data=[
                    go.Mesh3d(z=speed[k].tolist(), intensity=speed[k].tolist()),
                    go.Scatter(x=[float(t)], y=[float(reconstructed[k] * 1e6)]),
                    go.Scatter(x=[float(t), float(t)]),
                ],
                layout=go.Layout(
                    title=dict(
                        text=f"Combined inlet velocity | t = {t:.4f} s | cycle {t/float(p['period_s'])*100:.1f}%"
                    )
                ),
            )
        )
    fig.frames = frames
    frame_opts = {
        "frame": {"duration": 40, "redraw": True},
        "transition": {"duration": 0},
        "fromcurrent": True,
    }
    steps = [
        dict(
            method="animate",
            label=f"{t:.3f}",
            args=[
                [str(k)],
                {
                    "mode": "immediate",
                    "frame": {"duration": 0, "redraw": True},
                    "transition": {"duration": 0},
                },
            ],
        )
        for k, t in enumerate(times)
    ]
    fig.update_layout(
        template="plotly_dark",
        height=700,
        title="Combined inlet velocity | t = 0 s",
        margin=dict(l=40, r=30, t=100, b=130),
        uirevision="keep-camera",
        scene=dict(
            xaxis_title="Inlet x (mm)",
            yaxis_title="Inlet y (mm)",
            zaxis_title="Axial velocity (cm/s)",
            zaxis=dict(range=[low - 0.08 * span, high + 0.08 * span]),
            aspectmode="manual",
            aspectratio=dict(x=1, y=1, z=0.7),
            camera=dict(eye=dict(x=1.5, y=1.5, z=1.1)),
            uirevision="keep-camera",
        ),
        legend=dict(orientation="h", y=1.08, x=0.53),
        sliders=[
            dict(
                steps=steps,
                active=0,
                x=0.18,
                len=0.80,
                y=-0.1,
                currentvalue=dict(prefix="Time (s): "),
                transition=dict(duration=0),
            )
        ],
        updatemenus=[
            dict(
                type="buttons",
                direction="left",
                x=0,
                y=-0.1,
                buttons=[
                    dict(label="Play", method="animate", args=[None, frame_opts]),
                    dict(
                        label="Pause",
                        method="animate",
                        args=[
                            [None],
                            {"mode": "immediate", "frame": {"duration": 0, "redraw": False}},
                        ],
                    ),
                ],
            )
        ],
    )
    fig.update_xaxes(title_text="Time (s)", range=[0, float(times[-1])], row=1, col=2)
    fig.update_yaxes(
        title_text="Inward flow (mL/s)", range=[qlow - pad, qhigh + pad], row=1, col=2
    )
    fig.write_html(
        str(path),
        include_plotlyjs=True,
        auto_play=False,
        config={"responsive": True, "displaylogo": False},
    )
