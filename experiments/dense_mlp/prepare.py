"""Prepare the pinned rectangular_ridges release in the geometry order of the checkpoint."""

import argparse
import csv
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import ARTIFACTS, DATA, SOURCE


REVISION = "b97d341ca60ad8731686161b962da9525164ec69"
POLS = ("TE", "TM")
TARGETS = ("P_nm", "w_nm", "h_nm")
N_GEOMETRIES = 5000
ORIGINAL_SIZE = 700
WAVELENGTHS = np.arange(500, 1701, 2)
ANGLES = np.arange(81)
ORDERS = np.arange(-4, 3)

# SHA-256 over contiguous little-endian float32 values (independent of the .npy header).
HASHES = {
    "geometry": "1dec87386ac0e7f58a2b4bbcdfbd63a025841909f82bf167845a6bd7cfd643db",
    "TE": "d37dbfd2eeef54a603b88d9a1f05b6bfc71b6b61537c0ecd67c1ed93ded3318e",
    "TM": "9358f7adf588ea7a447d04f4110a7a47d39011724b6943158497e1d99ef1cb03",
}


def split_ids():
    """Return the archived train, validation, and test row IDs in their saved order."""
    with np.load(ARTIFACTS / "split.npz", allow_pickle=False) as saved:
        split = {key: saved[key] for key in ("train", "val", "test")}
    for key, expected in (("train", 4000), ("val", 500), ("test", 500)):
        if split[key].shape != (expected,) or not np.issubdtype(split[key].dtype, np.integer):
            raise ValueError(f"Unexpected {key} split")
    # Every prepared row must appear exactly once across the three splits.
    np.testing.assert_array_equal(np.sort(np.concatenate(list(split.values()))), np.arange(N_GEOMETRIES))
    return split


def manifest(folder):
    """Map (period, width, height) tuples in nm to native scan files for one polarization."""
    with (folder / "geometries.csv").open(newline="", encoding="utf-8-sig") as handle:
        rows = sorted(csv.DictReader(handle), key=lambda r: int(r["index"]))
    if [int(r["index"]) for r in rows] != list(range(N_GEOMETRIES)):
        raise ValueError(f"Expected all {N_GEOMETRIES} geometries from revision {REVISION} in {folder}")
    paths = {}
    for row in rows:
        key = tuple(float(row[name]) for name in TARGETS)
        filename = row["file"]
        if row["computed"] != "1" or key in paths or Path(filename).name != filename:
            raise ValueError(f"Unexpected geometry record in {folder}: {row['index']}")
        paths[key] = folder / filename
    return paths


def load_scan(path, pol, geometry=None, *, wavelength_slice=slice(250, 551), angle_slice=slice(0, 51)):
    """Read a [wavelengths, angles] array of linear zeroth-order transmission.

    The default window is 1,000–1,600 nm and 0–50°. If provided, geometry must
    match the metadata in the file.
    """
    with np.load(path, allow_pickle=False) as data:
        if data["polarization"].item() != pol or data["material"].item() != "aSiH":
            raise ValueError(f"Incorrect material or polarization in {path}")
        if geometry is not None and not np.array_equal(data["geometry"], geometry):
            raise ValueError(f"Geometry mismatch in {path}")
        for axis, expected in (("wavelengths", WAVELENGTHS), ("angles", ANGLES), ("orders", ORDERS)):
            if not np.array_equal(data[axis], expected):
                raise ValueError(f"Unexpected {axis} in {path}")
        transmission = data["T_orders"]
        if transmission.shape != (len(WAVELENGTHS), len(ANGLES), len(ORDERS)):
            raise ValueError(f"Unexpected transmission dimensions in {path}")
        zero = int(np.flatnonzero(ORDERS == 0)[0])
        cropped = np.ascontiguousarray(transmission[wavelength_slice, angle_slice, zero], dtype="<f4")
    if not np.isfinite(cropped).all():
        raise ValueError(f"Nonfinite transmission in {path}")
    return cropped


def verify_array(values, name):
    """Check an array's shape, layout, and content hash against the pinned release."""
    shape = (N_GEOMETRIES, 3) if name == "geometry" else (N_GEOMETRIES, 301, 51)
    if values.shape != shape or values.dtype != np.dtype("<f4") or not values.flags.c_contiguous:
        raise ValueError(f"Incorrect shape, layout or dtype for {name}.npy")
    if hashlib.sha256(values).hexdigest() != HASHES[name]:
        raise ValueError(f"{name}.npy differs from the data used to train this checkpoint")


def write_scans(path, keys, lookup, pol):
    """Write one polarization to disk one grating at a time in checkpoint row order."""
    values = np.lib.format.open_memmap(path, mode="w+", dtype="<f4", shape=(len(keys), 301, 51))
    try:
        for index, geometry in enumerate(keys):
            values[index] = load_scan(lookup[geometry], pol, geometry)
            if (index + 1) % 500 == 0:
                print(f"{pol}: {index + 1}/{len(keys)} scans", flush=True)
        values.flush()
        verify_array(values, pol)
    finally:
        del values


def prepare(source, output):
    """Verify existing arrays and build missing ones from the downloaded scans."""
    existing = set()
    for name in HASHES:
        path = output / f"{name}.npy"
        if path.exists():
            verify_array(np.load(path, mmap_mode="r", allow_pickle=False), name)
            existing.add(name)
    if len(existing) == len(HASHES):
        print(f"Verified all three prepared arrays in {output}")
        return
    lookup = {pol: manifest(source / "aSiH" / pol) for pol in POLS}
    if lookup["TE"].keys() != lookup["TM"].keys():
        raise ValueError("TE and TM describe different geometries")
    # The original release used native geometry order. Additions were sorted by P, w, h.
    native = list(lookup["TE"])
    keys = native[:ORIGINAL_SIZE] + sorted(native[ORIGINAL_SIZE:])
    geometry = np.asarray(keys, dtype="<f4")
    verify_array(geometry, "geometry")
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temp:
        stage = Path(temp)
        if "geometry" not in existing:
            np.save(stage / "geometry.npy", geometry, allow_pickle=False)
        for pol in POLS:
            if pol not in existing:
                write_scans(stage / f"{pol}.npy", keys, lookup[pol], pol)
        for path in stage.glob("*.npy"):
            path.replace(output / path.name)
    print(f"Prepared {len(keys)} verified paired gratings in {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE, help="Downloaded release containing aSiH/TE and aSiH/TM")
    parser.add_argument("--output", type=Path, default=DATA, help="Directory for geometry.npy, TE.npy and TM.npy")
    args = parser.parse_args()
    prepare(args.source, args.output)
