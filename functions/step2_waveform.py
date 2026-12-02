# ==============================================================================
# STEP 2 - PREPARE THE FLOW WAVEFORM
# ==============================================================================
"""Separate the cardiac pulse into a mean flow and sinusoidal harmonics.

INPUTS:  input/inlet.flow, settings.json and the step-1 NPZ.
OUTPUTS: output/[2]-prepare-waveform/: harmonic data, alpha report and check plots.

The numbered script in the main folder calls the functions below.
Coordinates and numerical arrays use SI units unless a variable states otherwise.
"""

from pathlib import Path
import json

import numpy as np

from .common import ROOT, _settings, _sha, _read_surface, _write_report, _figure


# ==========================================================================
# Flow-file reader: optional SimVascular header + time/flow columns
# ==========================================================================
def load_flow_waveform(flow_file):
    """Read two columns (time, Q), optionally preceded by an SV Npoints Nmodes header."""
    rows = []
    for line in Path(flow_file).read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            rows.append([float(v) for v in line.replace(",", " ").split()])
    if not rows or any(len(row) != 2 for row in rows):
        raise ValueError("Flow file needs two numeric columns: time and flow.")
    header = None
    if (
        rows[0][0] == len(rows) - 1
        and rows[0][0] >= 2
        and rows[0][1] >= 1
        and rows[0][1].is_integer()
    ):
        header, rows = rows[0], rows[1:]
    data = np.array(rows)
    if len(data) < 4 or not np.isfinite(data).all():
        raise ValueError("Need at least four finite waveform samples.")
    time, flow = data.T
    if abs(time[0]) > 1e-10 or np.any(np.diff(time) <= 0):
        raise ValueError("Time must start at zero, increase strictly, and be in seconds.")
    if abs(flow[-1] - flow[0]) > max(np.max(np.abs(flow)) * 1e-3, 1e-12):
        raise ValueError(
            "Waveform endpoints do not match; provide one continuous periodic cycle."
        )
    return time, flow, header


# ==========================================================================
# Main step-2 function
# ==========================================================================
def prepare_waveform(
    settings_file=ROOT / "settings.json", inlet_mesh_file=None, output_dir=None
):
    """Fit the periodic inward-positive flow and save complex Fourier amplitudes.

    Convention: Q(t)=Q_mean + real(sum(Q_hat[n]*exp(i*omega[n]*t))).
    SI output: seconds and m^3/s. Positive Q means inward normal direction.
    Step 1 is loaded for provenance checks and area/alpha diagnostics only.
    """

    # ==========================================================================
    # 1. Load settings and verify the step-1 geometry is current
    # ==========================================================================
    settings_file, cfg = _settings(settings_file)
    base = settings_file.parent
    output = Path(output_dir) if output_dir else base / "output" / "[2]-prepare-waveform"
    output.mkdir(parents=True, exist_ok=True)
    mesh_file = (
        Path(inlet_mesh_file)
        if inlet_mesh_file
        else base / "output/[1]-prepare-inlet/inlet_mesh.npz"
    )
    with np.load(mesh_file, allow_pickle=False) as geo:
        metadata = json.loads(str(geo["metadata_json"]))
        area = float(geo["triangle_area_m2"].sum())
    if metadata["settings_sha256"] != _sha(settings_file):
        raise ValueError("Settings changed since step 1. Rerun step 1 before step 2.")
    if metadata["inlet_sha256"] != _sha(base / cfg["inlet_file"]):
        raise ValueError("Inlet changed since step 1. Rerun step 1.")
    if metadata["wall_sha256"] is not None and metadata["wall_sha256"] != _sha(
        base / cfg["wall_file"]
    ):
        raise ValueError("Wall changed since step 1. Rerun step 1.")

    # ==========================================================================
    # 2. Read the pulse and convert to positive-inward SI flow
    # ==========================================================================
    source = (base / cfg["flow_file"]).resolve()
    time, q_original, header = load_flow_waveform(source)
    units = {"mL/s": 1e-6, "cm3/s": 1e-6, "m3/s": 1.0}
    if cfg["flow_rate_unit"] not in units or cfg["flow_sign_to_inward"] not in (-1, 1):
        raise ValueError("Specify supported flow units and flow_sign_to_inward of +1 or -1.")
    q = q_original * units[cfg["flow_rate_unit"]] * cfg["flow_sign_to_inward"]
    period = float(time[-1])
    harmonics = cfg["fourier_harmonics"]
    samples = cfg["fourier_sampling_points"]
    output_samples = cfg["output_time_samples"]
    if any(not isinstance(v, int) for v in (harmonics, samples, output_samples)):
        raise ValueError("Harmonic count and sample counts must be integers.")
    if harmonics < 1 or harmonics >= (len(time) - 1) / 2:
        raise ValueError("Too many harmonics for the supplied waveform samples.")
    if samples <= 2 * harmonics or output_samples <= 2 * harmonics + 1:
        raise ValueError("Increase Fourier/output sampling to resolve all harmonics.")

    # ==========================================================================
    # 3. Fourier decomposition: mean + complex harmonic amplitudes
    # ==========================================================================
    uniform_time = np.arange(samples) * period / samples
    uniform_q = np.interp(uniform_time, time, q)
    spectrum = np.fft.rfft(uniform_q) / samples
    mean = float(spectrum[0].real)
    q_hat = 2 * spectrum[1 : harmonics + 1]
    index = np.arange(1, harmonics + 1)
    omega = 2 * np.pi * index / period

    # ==========================================================================
    # 4. Reconstruct the pulse and measure fitting errors
    # ==========================================================================
    reconstruction = mean + np.real(np.exp(1j * np.outer(time, omega)) @ q_hat)
    dense_reconstruction = mean + np.real(np.exp(1j * np.outer(uniform_time, omega)) @ q_hat)
    error = reconstruction - q
    # Radius is area-equivalent only; the later noncircular solver uses actual triangles.
    equiv_radius = np.sqrt(area / np.pi)
    alpha = equiv_radius * np.sqrt(omega * cfg["density_kg_m3"] / cfg["dynamic_viscosity_pa_s"])
    report = {
        "schema_version": 1,
        "stage": "prepare_waveform",
        "settings_sha256": _sha(settings_file),
        "flow_source": str(source),
        "flow_sha256": _sha(source),
        "geometry_sha256": _sha(mesh_file),
        "flow_rate_unit_input": cfg["flow_rate_unit"],
        "flow_sign_to_inward": cfg["flow_sign_to_inward"],
        "convention": "Q_mean + real(sum(Q_hat * exp(i*omega*t))); Q positive inward; units m^3/s",
        "input_header": header,
        "period_s": period,
        "frequency_hz": 1 / period,
        "heart_rate_bpm": 60 / period,
        "harmonics": harmonics,
        "input_samples": len(time),
        "mean_inward_flow_ml_s": mean * 1e6,
        "input_range_ml_s": [float(q.min() * 1e6), float(q.max() * 1e6)],
        "reconstruction_rmse_ml_s": float(np.sqrt(np.mean(error**2)) * 1e6),
        "reconstruction_max_error_ml_s": float(np.max(np.abs(error)) * 1e6),
        "rmse_relative_to_peak": float(
            np.sqrt(np.mean(error**2)) / max(np.max(np.abs(q)), 1e-30)
        ),
        "fitted_range_ml_s": [
            float(dense_reconstruction.min() * 1e6),
            float(dense_reconstruction.max() * 1e6),
        ],
        "equivalent_radius_m": float(equiv_radius),
        "alpha1_area_equivalent": float(alpha[0]),
        "note": "Truncated Fourier fit may smooth sharp features; inspect waveform_check.png before solving.",
    }

    # ==========================================================================
    # 5. Save the harmonic coefficients for step 3
    # ==========================================================================
    target = output / "flow_harmonics.npz"
    np.savez_compressed(
        target,
        time_input_s=time,
        flow_input_original=q_original,
        flow_input_inward_m3_s=q,
        flow_reconstructed_m3_s=reconstruction,
        period_s=np.array(period),
        mean_flow_m3_s=np.array(mean),
        harmonic_indices=index,
        angular_frequencies_rad_s=omega,
        flow_coefficients_m3_s=q_hat,
        alpha_area_equivalent=alpha,
        area_m2=np.array(area),
        density_kg_m3=np.array(cfg["density_kg_m3"]),
        dynamic_viscosity_pa_s=np.array(cfg["dynamic_viscosity_pa_s"]),
        output_times_s=np.linspace(0, period, output_samples),
        metadata_json=np.array(json.dumps(report)),
    )
    _write_report(output / "summary.json", report)

    # ==========================================================================
    # 6. Write the alpha equation, variable values and harmonic table
    # ==========================================================================
    alpha_report = [
        "WOMERSLEY NUMBER REPORT (step 2)",
        "",
        "Equations:",
        "  A = sum of inlet triangle areas",
        "  R_eq = sqrt(A / pi)",
        "  f_1 = 1 / T; omega_1 = 2*pi / T",
        "  alpha_1 = R_eq * sqrt(rho * omega_1 / mu)",
        "          = R_eq * sqrt(2*pi*rho / (T*mu))",
        "  omega_n = n*omega_1; alpha_n = sqrt(n)*alpha_1",
        "",
        "Variables used (SI units):",
        f"  A      = {area:.12g} m^2 ({area*1e6:.6f} mm^2)",
        f"  R_eq   = {equiv_radius:.12g} m ({equiv_radius*1000:.6f} mm)",
        f"  T      = {period:.12g} s",
        f"  f_1    = {1/period:.12g} Hz",
        f"  omega_1= {omega[0]:.12g} rad/s",
        f"  rho    = {cfg['density_kg_m3']:.12g} kg/m^3",
        f"  mu     = {cfg['dynamic_viscosity_pa_s']:.12g} Pa s",
        f"  nu=mu/rho = {cfg['dynamic_viscosity_pa_s']/cfg['density_kg_m3']:.12g} m^2/s",
        "",
        f"Fundamental alpha_1 = {alpha[0]:.8f} (dimensionless)",
        "",
        "Harmonic n | frequency (Hz) | omega (rad/s) | alpha_n",
    ]
    alpha_report += [
        f"{n:10d} | {w/(2*np.pi):14.8f} | {w:13.8f} | {a:.8f}"
        for n, w, a in zip(index, omega, alpha)
    ]
    alpha_report += [
        "",
        "The 0 Hz steady component has alpha=0.",
        "This inlet is noncircular: R_eq is the AREA-EQUIVALENT radius, not a fitted circle.",
        "Alpha here is a reporting convention. Step 3 uses the actual inlet triangles,",
        "rho, mu and omega directly; it does not replace the inlet with a circle.",
        "Flow amplitude and mean flow do not enter the alpha calculation.",
    ]
    (output / "alpha_report.txt").write_text("\n".join(alpha_report) + "\n")

    # ==========================================================================
    # 7. Plot original versus reconstructed flow
    # ==========================================================================
    plt = _figure()
    fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
    ax.plot(time, q * 1e6, color="0.4", label="Input: positive inward")
    ax.plot(time, reconstruction * 1e6, "--", label=f"{harmonics}-harmonic reconstruction")
    ax.set(
        xlabel="Time (s)",
        ylabel="Inward flow (mL/s)",
        title=f"Period {period:g} s; mean {mean*1e6:.3f} mL/s",
    )
    ax.grid(alpha=0.2)
    ax.legend()
    fig.savefig(output / "waveform_check.png", dpi=160)
    plt.close(fig)

    # One-sided Fourier amplitudes: abs(Q_hat) is the peak amplitude of
    # each cosine component, not a power spectrum or a peak-to-peak value.
    # DC is the mean flow and has no oscillatory phase.

    # ==========================================================================
    # 8. Plot frequency-domain amplitudes and phases
    # ==========================================================================
    frequencies = omega / (2 * np.pi)
    amplitudes = np.abs(q_hat) * 1e6
    phases = np.angle(q_hat, deg=True)
    fig, (amp_ax, phase_ax) = plt.subplots(
        2,
        1,
        figsize=(9, 6),
        sharex=True,
        constrained_layout=True,
        gridspec_kw={"height_ratios": [2, 1]},
    )
    width = 0.55 / period
    amp_ax.bar([0], [mean * 1e6], width=width, color="0.55", label="DC: mean flow")
    amp_ax.bar(
        frequencies,
        amplitudes,
        width=width,
        color="tab:blue",
        label=f"Retained harmonics 1-{harmonics}",
    )
    amp_ax.set(
        ylabel="Flow amplitude (mL/s)",
        title=f"Inlet flow spectrum: fundamental {1/period:.3f} Hz, period {period:g} s",
    )
    amp_ax.grid(axis="y", alpha=0.2)
    amp_ax.set_axisbelow(True)
    amp_ax.legend(fontsize=9)
    # Do not display arbitrary phase for coefficients with negligible magnitude.
    valid_phase = amplitudes > max(np.max(amplitudes) * 1e-10, 1e-14)
    phase_ax.vlines(frequencies[valid_phase], 0, phases[valid_phase], color="tab:blue")
    phase_ax.plot(frequencies[valid_phase], phases[valid_phase], "o", color="tab:blue")
    phase_ax.axhline(0, color="0.6", lw=0.7)
    phase_ax.set(xlabel="Frequency (Hz)", ylabel="Phase (degrees)", ylim=(-190, 190))
    phase_ax.set_yticks([-180, -90, 0, 90, 180])
    phase_ax.set_xticks(np.r_[0, frequencies])
    phase_ax.set_xticklabels(
        [f"{f:.2f}" for f in np.r_[0, frequencies]], rotation=45, ha="right"
    )
    phase_ax.grid(alpha=0.2)
    fig.supxlabel(
        "Cosine reference: Q = mean + sum A cos(2 pi f t + phase); positive inward", fontsize=9
    )
    fig.savefig(output / "frequency_domain.png", dpi=160)
    plt.close(fig)
    return target
