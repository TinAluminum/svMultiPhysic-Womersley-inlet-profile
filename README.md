# Womersley inlet preparation

## Start here: project layout

The main folder contains the five numbered scripts you run, the settings,
and an optional inlet viewer. The longer calculations are grouped under
`functions/` in the same order as the steps.

```text
[4] Womersley/
    [1]-prepare-inlet.py
    [2]-prepare-waveform.py
    [3]-solve-profiles.py
    [4]-generate-velocity.py
    [5]-export-boundary.py
    settings.json
    plot_inlet.py
    requirements.txt
    functions/
        common.py
        step1_geometry.py
        step2_waveform.py
        step3_profiles.py
        finite_elements.py
        step4_velocity.py
        step5_export.py
    input/
    output/
```

Each Python file has `==============` section headers and plain-language
comments describing its role. Start by reading a numbered script, then open
the function module it imports. `functions/README.md` explains the call chain,
the mathematical variable names, and the mapping from the old helper filenames.

## Run the steps

Run these commands from this folder using its existing virtual environment:

```bash
.venv/bin/python "[1]-prepare-inlet.py"
.venv/bin/python "[2]-prepare-waveform.py"
.venv/bin/python "[3]-solve-profiles.py"
.venv/bin/python "[4]-generate-velocity.py"
.venv/bin/python "[5]-export-boundary.py"
```

Both scripts also run directly from the IDE. Their input paths are resolved relative
to `settings.json`, independent of the working directory. Dependencies are listed
in `requirements.txt`.

## Inputs and conventions

- The inlet and wall stay in `input/mesh-surfaces`; source files are never overwritten.
- `input/inlet.flow` is copied from the existing carotid
  `E_wall_parabolic_RCR_tune1` case (201 samples, 0.95-second period).
- That case has mesh coordinates in centimetres, density 1.06 g/cm^3, and
  viscosity 0.04 g/(cm s). Internal outputs use metres, seconds, kg/m^3,
  Pa s, and m^3/s. The waveform input uses mL/s.
- The supplied flow is negative for inward flow relative to the outward face
  normal. `flow_sign_to_inward = -1` converts it to positive inward flow.
- Inward orientation is inferred from wall nodes near the inlet. Inspect the
  step-1 normal in its summary. For another geometry, an explicit 3-component
  `inward_normal_override` is available if wall-based inference is ambiguous.
- Ten Fourier harmonics follow the original flow-file header. This is a
  truncation, not an exact reproduction of every sample; inspect fit errors.
- Do not change the pulse period independently of the waveform time column.

## Saved handoffs

1. `output/[1]-prepare-inlet/inlet_mesh.npz` contains `points_2d_m`,
   `points_3d_m`, `points_3d_original`, `triangles` (zero-based, oriented toward
   the inward normal), `global_node_ids` (original one-based solver IDs),
   `boundary_nodes`, `boundary_edges`, `boundary_mask`, triangle areas,
   nodal area integration weights, origin, plane basis, and inward normal.
   Source node ordering is preserved; no re-meshing occurs. Significant cap
   nonplanarity, disconnected components, and invalid boundary topology fail.
2. `output/[2]-prepare-waveform/flow_harmonics.npz` contains input and
   reconstructed waveforms, period, mean, frequencies, complex Fourier
   coefficients, fluid properties, and suggested one-cycle output times.
   Its convention is
   `Q(t) = mean_flow_m3_s + real(sum(flow_coefficients_m3_s * exp(1j*omega*t)))`.
   The mean (DC term) is stored separately from positive-frequency harmonics.

Each stage also saves `summary.json` and a check PNG. NPZ metadata records source
SHA-256 fingerprints, unit conversions, and settings. Step 2 rejects geometry
whose sources/settings changed since step 1; rerun both steps after edits.

Step 2 also saves `frequency_domain.png`: a one-sided amplitude spectrum of the
retained Fourier harmonics and their phase angles. The 0 Hz bar is mean flow.
Harmonic amplitudes are peak amplitudes in mL/s, not power or peak-to-peak
values. Phase uses a cosine reference relative to t=0 and the inward-positive
flow convention. DC and negligible-amplitude harmonics have no phase shown.

Load outputs without pickle:

```python
import numpy as np

with np.load("output/[1]-prepare-inlet/inlet_mesh.npz", allow_pickle=False) as f:
    xy = f["points_2d_m"]
    triangles = f["triangles"]

with np.load("output/[2]-prepare-waveform/flow_harmonics.npz", allow_pickle=False) as f:
    coefficients = f["flow_coefficients_m3_s"]
```

The reported alpha uses area-equivalent radius only as a descriptive convention.
The noncircular solver uses the actual triangles and boundary, not a circle.
Step 3 calculates frequency-domain velocities; time-domain animation and the
solver-ready boundary file are subsequent stages.

## Alpha report (step 2)

`output/[2]-prepare-waveform/alpha_report.txt` lists the equation, each variable
and SI value, the fundamental alpha and all retained harmonic alphas. Area and
radius are also shown in mm^2 and mm. No flow rate is used to calculate alpha.

## Spatial profiles (step 3)

The additional dependency is SciPy (included in `requirements.txt`).
`inlet_fem.py` assembles linear triangular stiffness and consistent mass
matrices and solves `(mu*K + i*omega*rho*M) w = b` for unit pressure-gradient
forcing. Boundary-node velocities are zero. The DC solve uses omega=0.

The mesh is refined twice by default (`profile_refinement_levels` in settings).
Refinement preserves the original node indices and cap boundary polygon.
Responses are normalized to unit complex flow, sampled on original nodes,
and normalized again using the ORIGINAL triangle integration weights. This
small flux correction ensures the later boundary file matches the requested
waveform when integrated over the simulation inlet mesh. It does not establish
that the original 3D mesh is sufficiently fine for all downstream CFD quantities.

Saved under `output/[3]-solve-profiles/`:

- `profile_response.npz`: original mesh/IDs, scalar axial steady velocity,
  complex harmonic velocities (nodes x harmonics, m/s), responses per unit
  flow (1/m^2), frequencies, output times, and refined-mesh reference responses.
  The mapping is `u(t) = steady_velocity_m_s +
  real(harmonic_velocity_m_s @ exp(1j*omega*t))`. Three-dimensional vectors
  are obtained later by multiplying these scalar fields by the inward normal.
- `profile_check.png`: steady velocity, first/last harmonic peak amplitudes,
  and their spatial phases RELATIVE TO FLOW, not relative to pressure or t=0.
- `summary.json`: linear residuals, wall and flow checks, provenance,
  original-node flux corrections, and one-coarser-level mesh comparison.
- `circular_validation.json`: independent circular analytical Womersley
  comparison at alpha=0, 2 and 6. The test uses a polygon approximating a circle;
  complex velocity errors include amplitude and phase and decrease on refinement.

Assumptions: Newtonian fluid, straight rigid duct, fully developed laminar flow
and periodic state. This inlet calculation does not simulate start-up, wall
motion, upstream curvature or the aneurysm itself. All profiles retain the mean
and complex flow coefficients from step 2. If physical settings change, rerun
steps 1, 2, and 3 in that order.

## Combined waveform and animation (step 4)

Run `[4]-generate-velocity.py` after step 3. It reconstructs the DC and all
complex harmonics at the saved output times (one full cycle, both endpoints).
Nothing is re-normalized in this stage. Positive axial velocity points along
the saved inward normal; negative values represent local reversal.

Saved under `output/[4]-generate-velocity/`:

- `inlet_velocity.npz`: scalar velocity `(time, node)` and 3D vectors
  `(time, node, component)` in m/s, times, original node IDs and coordinates,
  triangles, integrated/target flows and provenance metadata. This is the
  step-5 handoff; it is not yet an svMultiPhysics boundary file.
- `inlet_animation.html`: self-contained offline interactive 3D velocity
  surface and waveform; Play/Pause, a time slider, hover node IDs and camera
  rotation. The displayed surface HEIGHT represents velocity, not physical
  displacement. Playback is deliberately slowed and is not a real-time clock.
- `combined_flow_check.png` and `flow_check.csv`: original input, Fourier
  target and integrated combined velocity. The last two should coincide to
  numerical precision; raw-input differences reflect Fourier truncation.
- `point_velocity_check.png` and `point_velocities.csv`: combined histories
  at representative original nodes in the core, near the wall and on the wall.
  Selected locations and GlobalNodeIDs are in the summary and plot.
- `profile_snapshots.png`: four cycle positions, using the SAME velocity
  colour scale. These times are not necessarily the whole waveform's extrema.
- `summary.json`: flow conservation, zero wall velocity, periodic endpoints,
  velocity range, reverse-flow fraction and source/settings hashes.

Open the HTML in a browser. The plot can be rotated while paused and replayed
from the beginning by moving the slider back to zero. No server is required.
The plotting dependency Plotly is included in `requirements.txt`.

## svMultiPhysics boundary export (step 5)

Run `[5]-export-boundary.py`. Default solver length unit is cm, matching the
current carotid case: step-4 m/s vectors become cm/s. For a different solver
unit, use `--solver-length-unit m` (or `mm`). This changes exported velocities,
not the raw cap coordinates. Confirm physical solver units after any mesh scale.

Saved under `output/[5]-export-boundary/`:

- `inlet_womersley.vtp`: original inlet points/cells and GlobalNodeID, followed
  by 201 chronologically ordered three-component double velocity arrays named
  `velocity_<time>`. No additional point arrays are retained.
- `inlet_bc.xml`: only the inlet Add_BC snippet with Time_dependence General
  and Bct_file_path. Replace the old inlet block, not the whole solver XML.
- `HOW_TO_USE.txt`: copy instructions, units, sign convention, node mapping,
  endpoint/period rules and target-case requirements.
- `summary.json` and `export_flow_check.csv`: actual VTP read-back checks.

No existing simulation is changed or launched by this step. Use the same
inlet/volume mesh IDs; a remeshed case needs a new preprocessing run. The old
inlet Profile, Temporal_values_file_path and Impose_flux fields are not needed
with the supplied nodal vector histories. Solver temporal interpolation is
between the supplied samples; 201 samples include both endpoints of one cycle.

## Run all stages and preserve each case

Use `run_all.py --settings /absolute/path/to/settings.json --solver-length-unit cm` with this folder's `.venv/bin/python`. Each run copies its three inputs and settings to a unique `runs/run_DATE_TIME_ID/` directory beside the supplied settings, executes all five stages there, and creates a verified matching ZIP. The ZIP contains the complete `output/` tree and input copies. Existing outputs and archives are never overwritten; partial runs are retained on failure. Use `--runs-dir` to choose another destination. Individual numbered scripts retain their existing behavior.
