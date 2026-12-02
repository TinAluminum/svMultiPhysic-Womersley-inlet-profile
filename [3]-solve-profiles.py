# ==============================================================================
# RUN STEP 3: SOLVE-PROFILES
# ==============================================================================
"""Solve the steady and harmonic spatial velocity profiles.

INPUTS:  step-1 mesh + step-2 harmonics
OUTPUTS: output/[3]-solve-profiles/profile_response.npz

The numbered script in the main folder calls the functions below.
Coordinates and numerical arrays use SI units unless a variable states otherwise.
"""

from pathlib import Path
import argparse

from functions.step3_profiles import solve_profiles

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

    args = parser.parse_args()

    # The imported function performs the calculation and saves the handoff file.
    output_file = solve_profiles(args.settings)
    print(f"Saved: {output_file}")
