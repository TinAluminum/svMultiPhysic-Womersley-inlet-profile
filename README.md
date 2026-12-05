# Womersley inlet preparation

A flow waveform tells you how much fluid crosses the inlet at each moment.
This project turns that waveform into a velocity vector at every inlet mesh
node throughout one heartbeat. The final file lets svMultiPhysics prescribe
those velocities on the original inlet cap.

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
    run_all.py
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
the function module it imports. [The functions README](functions/README.md) explains the call chain,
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

The numbered scripts also run directly from an IDE. Their input paths are resolved relative
to `settings.json`, independent of the working directory. Dependencies are listed
in `requirements.txt`.

## How the five steps fit together

| Step | Reads | Passes forward |
|---|---|---|
| 1. Prepare the inlet | Inlet cap and nearby vessel wall | A 2D copy of the cap with its rim, inward direction and original node IDs |
| 2. Prepare the waveform | One cycle of flow rate and the prepared cap | Mean flow, sinusoidal amplitudes and phases, and output times |
| 3. Solve spatial profiles | Prepared cap, waveform harmonics and fluid properties | A steady velocity profile and one oscillating profile per harmonic |
| 4. Generate velocities | Spatial profiles, waveform and cap geometry | A 3D velocity vector at every original node and output time |
| 5. Export the boundary | Node-by-node velocity history and original inlet cap | An svMultiPhysics VTP boundary file and an XML snippet |

### 1. Prepare the inlet geometry

**Input.** The inlet cap is the triangulated surface across the vessel opening.
The bundled case uses `input/mesh-surfaces/C_ICA_UPost_in.vtp` for the cap and
`input/mesh-surfaces/main_wall.vtp` to identify which side leads into the vessel.
The cap carries the original `GlobalNodeID` values used by the solver.

**What the code does.** It converts the cap coordinates from the configured
mesh unit to metres, fits a plane through the nodes, and projects the
triangles onto that plane. This gives step 3 a 2D cross-section to solve on.
The code looks at nearby wall nodes to choose the inward-pointing normal.
If that direction is ambiguous, set `inward_normal_override` in
`settings.json`.

The code finds the rim by counting how many triangles share each edge.
An edge used by only one triangle belongs to the rim. Those rim nodes will
have zero velocity because they touch the vessel wall. For each triangle,
the code also assigns one third of its area to each corner node. The resulting
nodal area weights let later steps integrate velocity over the cap to recover
the total flow rate. The code checks that the cap is sufficiently flat and
connected and that its rim forms closed loops.

**Output.** In `output/[1]-prepare-inlet/`, `inlet_mesh.npz` stores the 2D
triangles, rim nodes, area weights, inward normal, and original 3D coordinates
and node IDs. The source cap stays intact. Open `inlet_mesh_check.png` to see
the rim and interior nodes, and check the area and inward normal in
`summary.json`.

### 2. Prepare the flow waveform

**Input.** `input/inlet.flow` contains time in seconds and volumetric flow
rate for one heartbeat. The time starts at zero and the first and last flow
values should agree so the cycle can repeat. The bundled carotid waveform
has 201 samples over 0.95 seconds. This step also reads the cap area from step 1
and the settings for flow units, sign, fluid properties and harmonic count.

**What the code does.** It converts the flow from mL/s to m³/s and applies
`flow_sign_to_inward` so positive flow points into the vessel. It linearly
interpolates the samples onto an evenly spaced time grid, then uses a fast
Fourier transform to split the pulse into a mean and sinusoidal components.
The first harmonic oscillates once per heartbeat, the second twice, and so
on. Each complex coefficient stores how large that oscillation is and
where it starts in its cycle. The bundled settings retain ten harmonics.
The code adds them back to the mean and measures the difference from the
original samples. Sharp changes in the input can be smoothed by this fit.

It also reports a Womersley number for each harmonic,
`alpha = R * sqrt(omega * rho / mu)`. Here `R = sqrt(area / pi)` is the
radius of a circle with the same area. This number describes the balance of
unsteady inertia and viscosity at that frequency. Step 3 uses the actual
cap shape for its solve.

**Output.** In `output/[2]-prepare-waveform/`, `flow_harmonics.npz` stores
the mean flow, complex coefficients, frequencies, fluid properties and
output times across one cycle. `waveform_check.png` overlays the raw and
reconstructed curves. `frequency_domain.png` shows the retained peak
amplitudes and phases, with mean flow at 0 Hz. `alpha_report.txt` lists the
values used in the Womersley-number calculation, and `summary.json` records
the fit error and cycle timing.

### 3. Solve the velocity profile for each frequency

**Input.** This step combines the cap triangles, rim nodes and area weights
from step 1 with the mean flow, harmonics, density and viscosity from step 2.
The bundled settings use 1060 kg/m³ and 0.004 Pa·s.

**What the code does.** The flow waveform gives one total flow rate for the
whole inlet. This step figures out how that flow is distributed across the
cross-section. It models fully developed laminar flow of a Newtonian fluid
in a straight, rigid duct with the shape of the inlet cap. Each velocity
profile is axial, with zero velocity at the rim.

`functions/finite_elements.py` subdivides the cap triangles (twice by
default), then assembles the linear triangular finite-element equations.
For each angular frequency `omega`, it solves
`(mu*K + i*omega*rho*M) w = b` for the response to a unit axial pressure
gradient. `K` represents viscous diffusion, `M` represents how fluid inertia
enters the equations, and `b` represents the forcing. The mean-flow solve
uses `omega = 0`. At positive frequencies, the complex solution captures
both the size of the velocity oscillation and how its timing varies across
the section.

The code scales each response to unit integrated flow, takes the values at
the original cap nodes, and checks the integral again using the original
area weights. It rescales those values to unit flow on the original mesh,
then multiplies by the corresponding mean or complex flow coefficient.
This makes the exported profiles carry the specified flow when integrated
over the solver's inlet cap.

**Output.** In `output/[3]-solve-profiles/`, `profile_response.npz` stores
the steady axial velocity and the complex axial velocity for each harmonic
at every original node, plus refined-mesh reference data.
`profile_check.png` shows the steady profile and the first and last
harmonics, with phase measured relative to the corresponding flow harmonic.
`summary.json` records equation residuals, flow and wall checks, and a
comparison against one fewer refinement level when refinement is enabled.
`circular_validation.json` compares the finite-element solution against the
analytical circular Womersley solution at alpha values of 0, 2 and 6.

### 4. Generate velocities over one heartbeat

**Input.** This step reads the profiles from step 3, the waveform and output
times from step 2, and the original cap geometry from step 1.

**What the code does.** At each output time it evaluates each sinusoidal
velocity contribution at every node and adds those contributions to the
steady velocity. It multiplies the resulting scalar speed, with its sign,
by the inward unit normal to obtain the three velocity components. A
negative axial value means local flow reversal. The default 201 output
times include both ends of one cycle. The code checks that velocities
repeat at those endpoints, that the rim stays at zero, and that integrating
the velocities over the cap reproduces the Fourier-fitted flow.

**Output.** In `output/[4]-generate-velocity/`, `inlet_velocity.npz` stores
the velocities in m/s by time and original node, along with the node IDs,
coordinates and flow checks needed for export. Open `inlet_animation.html`
in a browser to play or scrub through the cycle. The height of the plotted
surface represents axial velocity. `combined_flow_check.png` and
`flow_check.csv` compare the original, fitted and integrated flow curves.
`point_velocity_check.png` and `point_velocities.csv` track representative
core, near-wall and wall nodes. `profile_snapshots.png` shows four snapshots
with a common color scale. `summary.json` records the main checks.

### 5. Export the svMultiPhysics boundary condition

**Input.** This step reads the velocity history from step 4, the original
inlet VTP, and the target solver length unit. The default is cm. Use
`--solver-length-unit m` or `--solver-length-unit mm` if the solver uses
another physical length unit after mesh scaling.

**What the code does.** It checks that the velocity history matches the
original cap's coordinates and node IDs. It copies the cap geometry, keeps
its `GlobalNodeID` values, and writes a three-component array named
`velocity_<time>` for each output time, in chronological order. The
conversion applies to the velocities, so the default export converts m/s
to cm/s while preserving the original cap coordinates. The code then reads
the written VTP back and checks the node mapping, array order, velocity
values and integrated flow.

**Output.** In `output/[5]-export-boundary/`, `inlet_womersley.vtp` is the
boundary file. `inlet_bc.xml` contains the inlet `Add_BC` block with
`Time_dependence` set to `General` and `Bct_file_path` pointing to the VTP.
`HOW_TO_USE.txt` explains how to copy the VTP into the solver run folder and
replace the existing inlet block. Use the same mesh and node IDs in the
simulation. The supplied block already prescribes the full velocity history,
so it takes the place of the old `Profile`, `Temporal_values_file_path`, and
`Impose_flux` entries. `summary.json` and `export_flow_check.csv` record the
read-back checks. This step writes the export files locally for you to copy
into the target simulation.

## Change the inputs

Set the file paths, units and physical properties in `settings.json`. The
bundled inputs come from the carotid `E_wall_parabolic_RCR_tune1` case,
whose coordinates are in cm and whose flow sign is negative for inward flow.
The pipeline uses SI units internally. To change the period, supply the
desired cycle in the waveform time column. After changing the settings or
remeshing the inlet, rerun the steps in order so each saved handoff reflects
the current inputs.

## Run all stages and preserve each case

Use `run_all.py --settings /absolute/path/to/settings.json --solver-length-unit cm` with this folder's `.venv/bin/python`. Each run copies its three inputs and settings to a unique `runs/run_DATE_TIME_ID/` directory beside the supplied settings, executes all five stages there, and creates a verified matching ZIP. The ZIP contains the complete `output/` tree and input copies. Existing outputs and archives are never overwritten; partial runs are retained on failure. Use `--runs-dir` to choose another destination. Individual numbered scripts retain their existing behavior.
