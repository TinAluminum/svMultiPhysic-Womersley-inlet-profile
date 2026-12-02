# ==============================================================================
# RUN STEP 5: EXPORT-BOUNDARY
# ==============================================================================
"""Export velocity histories for svMultiPhysics.

INPUTS:  step-4 velocities + original inlet
OUTPUTS: output/[5]-export-boundary/inlet_womersley.vtp

The numbered script in the main folder calls the functions below.
Coordinates and numerical arrays use SI units unless a variable states otherwise.
"""

from pathlib import Path
import argparse

from functions.step5_export import export_boundary

# This resolves paths correctly even when the script is run from another folder.
PROJECT_FOLDER = Path(__file__).resolve().parent

# ==========================================================================
# Run this section when executing the file, not when importing it
# ==========================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--settings",
        type=Path,
        default=PROJECT_FOLDER / "settings.json",
        help="Path to the shared input and physical settings.",
    )
    parser.add_argument(
        "--solver-length-unit",
        choices=["m", "cm", "mm"],
        default="cm",
        help="Physical solver length unit (default cm); exported velocities use this unit/s.",
    )

    args = parser.parse_args()

    # The imported function performs the calculation and saves the handoff file.
    output_file = export_boundary(args.settings, solver_length_unit=args.solver_length_unit)
    print(f"Saved: {output_file}")
