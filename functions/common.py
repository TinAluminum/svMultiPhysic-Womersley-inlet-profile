# ==============================================================================
# SHARED UTILITIES
# ==============================================================================
"""Small file, settings and plotting helpers shared by all steps.

INPUTS:  File paths, JSON settings and VTK surfaces.
OUTPUTS: Validated settings, mesh arrays, fingerprints and reports.

The numbered script in the main folder calls the functions below.
Coordinates and numerical arrays use SI units unless a variable states otherwise.
"""

from pathlib import Path
import hashlib
import json

import numpy as np

# This module is inside functions/, so the project is one level above it.
ROOT = Path(__file__).resolve().parent.parent


# ==========================================================================
# File fingerprints: detect changed inputs
# ==========================================================================
def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ==========================================================================
# Read settings and validate physical properties
# ==========================================================================
def _settings(path):
    path = Path(path).resolve()
    cfg = json.loads(path.read_text())
    for key in ("density_kg_m3", "dynamic_viscosity_pa_s"):
        if not np.isfinite(cfg[key]) or cfg[key] <= 0:
            raise ValueError(f"{key} must be positive and finite.")
    return path, cfg


# ==========================================================================
# Read a VTK surface without opening a graphics window
# ==========================================================================
def _read_surface(path):
    # Import only the VTK modules needed for IO (no graphics window).
    from vtkmodules.vtkIOXML import vtkXMLPolyDataReader
    from vtkmodules.util.numpy_support import vtk_to_numpy

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    reader = vtkXMLPolyDataReader()
    reader.SetFileName(str(path))
    reader.Update()
    mesh = reader.GetOutput()
    if mesh.GetNumberOfPoints() < 3 or mesh.GetNumberOfCells() == 0:
        raise ValueError(f"Empty or invalid surface: {path}")
    xyz = vtk_to_numpy(mesh.GetPoints().GetData()).astype(float).copy()
    if not np.isfinite(xyz).all():
        raise ValueError(f"Non-finite coordinates in {path}")
    return mesh, xyz


# ==========================================================================
# Save a human-readable JSON summary
# ==========================================================================
def _write_report(path, report):
    Path(path).write_text(json.dumps(report, indent=2) + "\n")


# ==========================================================================
# Use a noninteractive plotting backend for PNG output
# ==========================================================================
def _figure():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt
