"""Refractive indices. Convention: complex index n - j k (losses if k > 0)."""
from pathlib import Path
import numpy as np


def load_index(path):
    """Reads an index table (wavelength in nm, n, k) and returns a function lambda_nm -> n - j k.

    Format: three columns separated by spaces, tabs or commas; header and text lines are skipped.
    The file is mandatory: if it is missing, we stop. No silent default value.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Index file not found: {path.resolve()}")
    rows = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            values = [float(v) for v in line.replace(",", " ").split()]
        except ValueError:
            continue                                     # header or comment line
        if len(values) >= 3:
            rows.append(values[:3])
    if not rows:
        raise ValueError(f"No (wavelength, n, k) rows found in {path}")
    table = np.array(sorted(rows))
    lam, n, k = table.T

    def index(wavelengths_nm):
        wavelengths_nm = np.asarray(wavelengths_nm, float)
        if wavelengths_nm.min() < lam[0] or wavelengths_nm.max() > lam[-1]:
            raise ValueError(f"Wavelengths outside the file {path.name} ({lam[0]:g} to {lam[-1]:g} nm)")
        return np.interp(wavelengths_nm, lam, n) - 1j*np.interp(wavelengths_nm, lam, k)

    return index


def silica_index(wavelengths_nm):
    """Fused silica, Sellmeier formula (Malitson 1965). Valid from 210 nm to 3.7 um."""
    l2 = (np.asarray(wavelengths_nm, float)*1e-3)**2
    return np.sqrt(1 + 0.6961663*l2/(l2 - 0.0684043**2)
                     + 0.4079426*l2/(l2 - 0.1162414**2)
                     + 0.8974794*l2/(l2 - 9.896161**2))
