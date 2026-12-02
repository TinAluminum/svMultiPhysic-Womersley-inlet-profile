# ==============================================================================
# STEP 5 - EXPORT TO svMultiPhysics
# ==============================================================================
"""Write the combined nodal velocities in the solver boundary-file format.

INPUTS:  The step-4 velocity history and the original inlet cap.
OUTPUTS: output/[5]-export-boundary/: VTP boundary file, XML snippet and checks.

The numbered script in the main folder calls the functions below.
Coordinates and numerical arrays use SI units unless a variable states otherwise.
"""

from pathlib import Path
import json
import xml.etree.ElementTree as ET

import numpy as np

from .common import ROOT, _settings, _sha, _read_surface, _write_report


# ==========================================================================
# Export boundary
# ==========================================================================
def export_boundary(
    settings_file=ROOT / "settings.json", output_dir=None, *, solver_length_unit="cm"
):
    """Write bct.vtp with original cap topology, GlobalNodeID and nodal vectors.

    Time remains in seconds. Velocity is converted from m/s to solver length/s.
    Mesh coordinates remain identical to the source cap, including its raw units.
    The solver uses GlobalNodeID to map boundary data; coordinates are not scaled
    by this exporter. The same global IDs must belong to the target volume mesh.
    """
    from vtkmodules.vtkCommonDataModel import vtkPolyData
    from vtkmodules.vtkIOXML import vtkXMLPolyDataWriter, vtkXMLPolyDataReader
    from vtkmodules.util.numpy_support import numpy_to_vtk, vtk_to_numpy

    # ==========================================================================
    # 1. Load inputs and reject outdated upstream files
    # ==========================================================================
    settings_file, cfg = _settings(settings_file)
    base = settings_file.parent
    input_file = base / "output/[4]-generate-velocity/inlet_velocity.npz"
    profile_file = base / "output/[3]-solve-profiles/profile_response.npz"
    flow_file = base / "output/[2]-prepare-waveform/flow_harmonics.npz"
    geo_file = base / "output/[1]-prepare-inlet/inlet_mesh.npz"
    with np.load(input_file, allow_pickle=False) as f:
        data = {key: f[key].copy() for key in f.files}
    meta = json.loads(str(data["metadata_json"]))
    with np.load(profile_file, allow_pickle=False) as f:
        pm = json.loads(str(f["metadata_json"]))
    with np.load(geo_file, allow_pickle=False) as f:
        gm = json.loads(str(f["metadata_json"]))
    with np.load(flow_file, allow_pickle=False) as f:
        fm = json.loads(str(f["metadata_json"]))
    if any(m["settings_sha256"] != _sha(settings_file) for m in (meta, pm, gm, fm)):
        raise ValueError("Settings changed: rerun steps 1-4 before export.")
    if (
        meta["profile_sha256"] != _sha(profile_file)
        or meta["waveform_sha256"] != _sha(flow_file)
        or pm["geometry_sha256"] != _sha(geo_file)
        or pm["waveform_sha256"] != _sha(flow_file)
    ):
        raise ValueError("Upstream output changed: rerun steps 2-4 as needed.")
    source = (base / cfg["inlet_file"]).resolve()
    if gm["inlet_sha256"] != _sha(source) or fm["flow_sha256"] != _sha(base / cfg["flow_file"]):
        raise ValueError("Source inlet/flow changed: rerun steps 1-4.")
    if gm["wall_sha256"] is not None and gm["wall_sha256"] != _sha(base / cfg["wall_file"]):
        raise ValueError("Source wall changed: rerun steps 1-4.")

    # ==========================================================================
    # 2. Convert m/s to the solver length unit per second
    # ==========================================================================
    length_to_m = {"m": 1.0, "cm": 0.01, "mm": 0.001}
    if solver_length_unit not in length_to_m:
        raise ValueError("solver_length_unit must be m, cm or mm.")
    conversion = 1 / length_to_m[solver_length_unit]
    times, velocities = data["times_s"], data["velocity_m_s"]
    if (
        times.ndim != 1
        or len(times) < 2
        or abs(times[0]) > 1e-12
        or np.any(np.diff(times) <= 0)
        or not np.isfinite(times).all()
    ):
        raise ValueError("BCT times must start at zero and increase strictly.")
    if not np.isclose(times[-1], float(data["period_s"]), rtol=0, atol=1e-12):
        raise ValueError("Last BCT time must equal the cycle period.")
    names = [f"velocity_{t:.12f}" for t in times]
    parsed_times = np.array([float(name[9:]) for name in names])
    if len(set(names)) != len(times) or np.any(np.diff(parsed_times) <= 0):
        raise ValueError("Time labels collide at 12 decimals; use a larger time scale.")

    # ==========================================================================
    # 3. Match the original inlet coordinates and GlobalNodeID values
    # ==========================================================================
    mesh, points = _read_surface(source)
    ids = vtk_to_numpy(mesh.GetPointData().GetArray("GlobalNodeID")).astype(np.int64)
    if not np.array_equal(ids, data["global_node_ids"]) or not np.array_equal(
        points, data["points_3d_original"]
    ):
        raise ValueError("Original cap coordinates/IDs do not match the step-4 data.")
    if velocities.shape != (len(times), len(ids), 3) or not np.isfinite(velocities).all():
        raise ValueError("Expected finite (time, original_node, 3) velocity array.")
    boundary = data["boundary_nodes"]
    if (
        np.max(np.abs(velocities[:, boundary])) > 1e-12
        or np.max(np.abs(velocities[-1] - velocities[0])) > 1e-10
    ):
        raise ValueError("Wall or periodic endpoint check failed.")

    # ==========================================================================
    # 4. Write the original cap with chronological velocity arrays
    # ==========================================================================
    output = Path(output_dir) if output_dir else base / "output/[5]-export-boundary"
    output.mkdir(parents=True, exist_ok=True)
    cap = vtkPolyData()
    cap.DeepCopy(mesh)
    # Keep only the arrays expected by read_bct: IDs first, then velocity arrays
    # in strictly chronological order. Do not retain unrelated source arrays.
    cap.GetPointData().Initialize()
    cap.GetCellData().Initialize()
    cap.GetFieldData().Initialize()
    # The solver's VTK reader expects vtkIntArray, not vtkLongLongArray.
    if np.any(ids > np.iinfo(np.int32).max) or np.any(ids < 1):
        raise ValueError("GlobalNodeID must fit a positive 32-bit solver integer.")
    id_array = numpy_to_vtk(ids.astype(np.int32), deep=True)
    id_array.SetName("GlobalNodeID")
    cap.GetPointData().AddArray(id_array)
    for name, values in zip(names, velocities):
        array = numpy_to_vtk(
            np.ascontiguousarray(values * conversion, dtype=np.float64), deep=True
        )
        array.SetName(name)
        cap.GetPointData().AddArray(array)
    target = output / "inlet_womersley.vtp"
    writer = vtkXMLPolyDataWriter()
    writer.SetFileName(str(target))
    writer.SetInputData(cap)
    writer.SetDataModeToAppended()
    writer.SetCompressorTypeToZLib()
    if writer.Write() != 1:
        raise RuntimeError("Failed to write inlet boundary file.")

    # Read the actual serialized file and verify values, order, units and flow.

    # ==========================================================================
    # 5. Read the exported file back and verify velocities and flow
    # ==========================================================================
    reader = vtkXMLPolyDataReader()
    reader.SetFileName(str(target))
    reader.Update()
    loaded = reader.GetOutput()
    pd = loaded.GetPointData()
    actual_names = [pd.GetArrayName(i) for i in range(pd.GetNumberOfArrays())]
    if actual_names != ["GlobalNodeID"] + names:
        raise RuntimeError("Exported array ordering changed.")
    if (
        loaded.GetNumberOfCells() != mesh.GetNumberOfCells()
        or not np.array_equal(vtk_to_numpy(pd.GetArray("GlobalNodeID")), ids)
        or not np.array_equal(vtk_to_numpy(loaded.GetPoints().GetData()), points)
    ):
        raise RuntimeError("Export changed cap geometry or node IDs.")
    exported = np.stack([vtk_to_numpy(pd.GetArray(name)) for name in names])
    reread_si = exported / conversion
    error = float(np.max(np.abs(reread_si - velocities)))
    normal = data["inward_normal"]
    flow_si = (reread_si @ normal) @ data["nodal_area_weights_m2"]
    flow_error = float(np.max(np.abs(flow_si - data["reconstructed_flow_m3_s"])))
    if error > 1e-12 or flow_error > 1e-10 * max(np.max(np.abs(flow_si)), 1e-20):
        raise RuntimeError("Read-back velocity/flow check failed.")

    # ==========================================================================
    # 6. Write the XML snippet, summaries and usage instructions
    # ==========================================================================
    bc = ET.Element("Add_BC", name=source.stem)
    for key, value in [
        ("Type", "Dirichlet"),
        ("Time_dependence", "General"),
        ("Bct_file_path", target.name),
    ]:
        ET.SubElement(bc, key).text = value
    ET.indent(bc, space="    ")
    (output / "inlet_bc.xml").write_text(ET.tostring(bc, encoding="unicode") + "\n")
    report = {
        "schema_version": 1,
        "stage": "export_boundary",
        "settings_sha256": _sha(settings_file),
        "velocity_input_sha256": _sha(input_file),
        "bct_sha256": _sha(target),
        "inlet_name": source.stem,
        "points": len(ids),
        "cells": mesh.GetNumberOfCells(),
        "time_samples": len(times),
        "period_s": float(times[-1]),
        "source_mesh_length_unit": cfg["mesh_length_unit"],
        "solver_length_unit": solver_length_unit,
        "velocity_unit": solver_length_unit + "/s",
        "velocity_multiplier_from_m_s": conversion,
        "coordinates_preserved": True,
        "global_node_ids_preserved": True,
        "max_readback_velocity_error_m_s": error,
        "max_readback_flow_error_m3_s": flow_error,
        "peak_exported_speed": float(np.max(np.linalg.norm(exported, axis=2))),
        "first_array": names[0],
        "last_array": names[-1],
        "scope": "Validated file round-trip and flux; run a short solver case before full production simulation.",
    }
    _write_report(output / "summary.json", report)
    np.savetxt(
        output / "export_flow_check.csv",
        np.c_[
            times,
            data["reconstructed_flow_m3_s"] * 1e6,
            flow_si * 1e6,
            (flow_si - data["reconstructed_flow_m3_s"]) * 1e6,
        ],
        delimiter=",",
        comments="",
        header="time_s,target_inward_ml_s,exported_inward_ml_s,error_ml_s",
    )
    instructions = f"""USING THIS INLET WITH svMultiPhysics

1. Copy inlet_womersley.vtp into the simulation run directory next to solver.xml.
2. Replace ONLY the existing {source.stem} Add_BC block using inlet_bc.xml.
   This XML is a snippet, not a complete solver input file.
3. Keep the Add_face name and its inlet cap path unchanged. This file belongs
   to the original {len(ids)}-node cap; it is not transferable to a different mesh.
4. Remove the old inlet Temporal_values_file_path, Profile and Impose_flux
   entries from that block. Velocities are already prescribed at every node.
   Do not apply another waveform, flow sign flip or spatial profile.
5. The boundary values are {solver_length_unit}/s. This export multiplies step-4 m/s by {conversion:g}.
   The raw cap coordinates stay in {cfg['mesh_length_unit']}. Confirm the target
   solver uses {solver_length_unit} as its physical length unit after Mesh_scale_factor.
6. Time is seconds, starts at zero and ends at {times[-1]:.12g}. Both endpoints
   contain matching velocities. The reader uses the last time as the period.
7. The vectors point along the inward normal; positive scalar flow is inward.
   An outward-normal flux integral will therefore be negative for inflow.
8. Check GlobalNodeID compatibility with the target volume mesh and run a few
   solver steps before starting a full simulation. A remesh needs a new export.

The existing simulation files have NOT been edited. This creates boundary data,
not a CMM initialization, full solver case, or restart. CMM/FSI settings, outlet
conditions, units and initial fields remain the responsibility of the target case.
The exported pulse is the 10-harmonic (or configured harmonic count) waveform,
not an exact interpolation of every raw flow sample.
"""
    (output / "HOW_TO_USE.txt").write_text(instructions)
    return target
