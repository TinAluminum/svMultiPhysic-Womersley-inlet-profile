# Calculation functions: read in step order

You normally run the numbered Python scripts in the parent folder.
These modules contain their reusable calculations. Each file begins with its
purpose, inputs, outputs, and `==============` section dividers.

| Read order | Module | Main function | Purpose |
|---|---|---|---|
| 1 | `step1_geometry.py` | `prepare_inlet_mesh()` | Prepare inlet geometry and find boundary nodes |
| 2 | `step2_waveform.py` | `prepare_waveform()` | Split the input flow into mean and harmonic components |
| 3 | `step3_profiles.py` | `solve_profiles()` | Coordinate the spatial velocity calculations |
| 3, mathematics | `finite_elements.py` | `assemble_matrices()`, `solve_responses()` | Refine triangles, assemble the FEM equations, solve and validate |
| 4 | `step4_velocity.py` | `generate_velocity()` | Combine harmonics, animate and check the waveform |
| 5 | `step5_export.py` | `export_boundary()` | Write the svMultiPhysics boundary file and verify it |
| As needed | `common.py` | Shared utilities | Read settings/files, fingerprint inputs, save reports and plots |

For example:

```python
from functions.step3_profiles import solve_profiles

output_file = solve_profiles()
```

## Names used in the calculations

- `xy`: two coordinates in the inlet plane, in metres.
- `triangles`: three zero-based array indices for each mesh triangle.
- `GlobalNodeID`: original one-based solver node identifier; distinct from an array index.
- `rho`, `mu`: fluid density and dynamic viscosity in SI units.
- `omega`: angular frequency in radians per second.
- `K`, `M`: finite-element stiffness and consistent mass matrices.
- `w`: nodal response to a unit pressure gradient.
- `H`: nodal response normalized to one unit of integrated flow.
- `q_hat`: complex flow coefficient; its magnitude and angle encode amplitude and phase.
- `scalar`: axial velocity along the inward normal.
- `vector`: the three Cartesian velocity components.

Comments identify units and conventions near the calculations. Changing the
physical inputs normally only requires editing `settings.json` in the parent folder.

## Old names

The former `womersley_steps.py` was split into `common.py` and the step-1,
step-2 and step-3 modules. `inlet_fem.py` became `finite_elements.py`;
`inlet_time.py` became `step4_velocity.py`; `inlet_export.py` became
`step5_export.py`. Update custom imports to use the module paths in this folder.
The numbered run-script names, settings and output-file schemas stay the same.
