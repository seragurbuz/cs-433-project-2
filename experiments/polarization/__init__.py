"""Paired and single-polarization grating recovery experiments."""
from pathlib import Path

import numpy as np

PACKAGE = Path(__file__).resolve().parent
ROOT = PACKAGE.parents[1]
IDS = PACKAGE.parent / "shared" / "data" / "ids.npz"
ARRAYS = ROOT / "cache" / "polarization.npz"
RUN = ROOT / "runs" / "polarization"


def prepared_arrays():
    """Open the cached training inputs created by the prepare command."""
    if not ARRAYS.is_file():
        raise FileNotFoundError(
            f"Missing {ARRAYS}. Run python -m experiments.polarization.prepare first."
        )
    return np.load(ARRAYS, allow_pickle=False)
