"""Read the paired chip4 transmission scans from the laboratory ZIP archive."""

import io
import re
import zipfile

import numpy as np


CHIP4_SWEEPS = {"TE": "meas5", "TM": "meas6"}
CHIP4_WAVELENGTHS = np.arange(600, 1201, 2)


def _read_trace(archive, filename, *, angle=None, polarization=None):
    """Read a wavelength axis and power levels without loading object fields."""
    with np.load(io.BytesIO(archive.read(filename)), allow_pickle=False) as trace:
        waves, levels = trace["wavelength"], trace["amplitude"]
        if angle is not None and float(trace["theta"]) != angle:
            raise ValueError(f"Filename and theta disagree in {filename}")
        if polarization is not None and trace["sample_name"].item() != polarization:
            raise ValueError(f"Unexpected reference polarization in {filename}")
    if (waves.ndim != 1 or len(waves) < 2 or waves.shape != levels.shape
            or not np.isfinite(waves).all() or not np.isfinite(levels).all()
            or not np.all(np.diff(waves) > 0)):
        raise ValueError(f"Invalid wavelength or amplitude trace in {filename}")
    return waves, levels


def load_chip4_pair(source, wavelengths, angles):
    """Return TE and TM arrays shaped [1, wavelengths, angles] in linear power ratios."""
    with zipfile.ZipFile(source) as archive:
        filenames = archive.namelist()
        result = {}
        for pol, sweep in CHIP4_SWEEPS.items():
            reference = [name for name in filenames if re.fullmatch(rf"{sweep}/ref-.*\.npz", name)]
            if len(reference) != 1:
                raise ValueError(f"Expected one {pol} reference in {sweep}")
            ref_wave, ref_level = _read_trace(archive, reference[0], polarization=pol)
            if wavelengths[0] < ref_wave[0] or wavelengths[-1] > ref_wave[-1]:
                raise ValueError(f"Requested wavelengths extend beyond the {pol} reference")
            # Interpret amplitude as log power. Interpolate powers before taking their ratio.
            ref_power = np.interp(wavelengths, ref_wave, 10 ** (ref_level / 10))
            scans = {}
            for name in filenames:
                match = re.fullmatch(rf"{sweep}/chip4-(\d+(?:\.\d+)?)deg-measu-.*\.npz", name)
                if match:
                    angle = float(match[1])
                    if angle in scans:
                        raise ValueError(f"Repeated {pol} scan at {angle:g} degrees")
                    scans[angle] = name
            columns = []
            for angle in angles:
                if angle not in scans:
                    raise ValueError(f"Missing {pol} scan at {angle:g} degrees")
                wave, level = _read_trace(archive, scans[angle], angle=angle)
                if wavelengths[0] < wave[0] or wavelengths[-1] > wave[-1]:
                    raise ValueError(f"Requested wavelengths extend beyond {scans[angle]}")
                columns.append(np.interp(wavelengths, wave, 10 ** (level / 10)) / ref_power)
            result[pol] = np.stack(columns, axis=-1).astype(np.float32)[None]
    return result
