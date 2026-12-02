# ==============================================================================
# RUN STEP 2: PREPARE-WAVEFORM
# ==============================================================================
"""Decompose the cardiac pulse into Fourier harmonics.

INPUTS:  input/inlet.flow + step-1 output
OUTPUTS: output/[2]-prepare-waveform/flow_harmonics.npz

The numbered script in the main folder calls the functions below.
Coordinates and numerical arrays use SI units unless a variable states otherwise.
"""

from pathlib import Path
import argparse

from functions.step2_waveform import prepare_waveform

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
    output_file = prepare_waveform(args.settings)
    print(f"Saved: {output_file}")
