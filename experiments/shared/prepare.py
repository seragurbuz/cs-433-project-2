"""Verify and prepare the sparse paired transmission maps used by the direct CNN."""
import argparse
import csv
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


DATA = Path(__file__).resolve().parent / "data"
REVISION = "b97d341ca60ad8731686161b962da9525164ec69"
POLS = ("TE", "TM")
N = 5000
AXES = {"wavelengths": np.arange(500, 1701, 2), "angles": np.arange(81),
        "orders": np.arange(-4, 3)}
# Digests are for little-endian float32 values in row-major order without file headers.
HASHES = {
    "geometry": "1dec87386ac0e7f58a2b4bbcdfbd63a025841909f82bf167845a6bd7cfd643db",
    "TE": "3a85de4bed9a80fc3c75c9994f6eed93ca43533a7f43d4f5e749bfb4530ed321",
    "TM": "985ecfcff1eed93491090e736b21531e4ae80e72d4c193fd0aec189fd4cfcba5",
}


def verify(name, values):
    shape = (N, 3 if name == "geometry" else 61 * 9)
    if values.shape != shape or values.dtype != np.dtype("<f4"):
        raise ValueError(f"Expected {shape} float32 values for {name}")
    if hashlib.sha256(np.ascontiguousarray(values)).hexdigest() != HASHES[name]:
        raise ValueError(f"{name} differs from the training data for revision {REVISION}")


def manifest(folder):
    paths = {}
    with (folder / "geometries.csv").open(newline="", encoding="utf-8-sig") as source:
        for row in csv.DictReader(source):
            shape = tuple(float(row[k]) for k in ("P_nm", "w_nm", "h_nm"))
            file = row["file"]
            if (shape in paths or row["computed"] != "1" or Path(file).name != file
                    or not file.endswith(".npz")):
                raise ValueError(f"Invalid geometry entry in {folder}: {file}")
            paths[shape] = folder / file
    if len(paths) != N:
        raise ValueError(f"Expected {N} completed geometries in {folder}, got {len(paths)}")
    return paths


def read_scan(path, pol, shape):
    with np.load(path, allow_pickle=False) as scan:
        if scan["material"].item() != "aSiH" or scan["polarization"].item() != pol:
            raise ValueError(f"Incorrect material or polarization in {path}")
        if not np.array_equal(scan["geometry"], shape):
            raise ValueError(f"Incorrect geometry in {path}")
        for name, axis in AXES.items():
            if not np.array_equal(scan[name], axis):
                raise ValueError(f"Unexpected {name} in {path}")
        transmission = scan["T_orders"]
        if transmission.shape != (601, 81, 7):
            raise ValueError(f"Unexpected T_orders shape in {path}")
        zero = np.flatnonzero(scan["orders"] == 0).item()
        return np.ascontiguousarray(transmission[::10, ::10, zero], dtype="<f4").reshape(-1)


def extract(source, pol, geometry):
    paths = manifest(source / "aSiH" / pol)
    if paths.keys() != set(map(tuple, geometry)):
        raise ValueError(f"The {pol} manifest does not match the pinned geometry set")
    values = np.empty((N, 61 * 9), dtype="<f4")
    for i, shape in enumerate(geometry):
        values[i] = read_scan(paths[tuple(shape)], pol, shape)
        if (i + 1) % 500 == 0:
            print(f"{pol} {i + 1}/{N}", flush=True)
    return values


def prepare(source, staging):
    with np.load(DATA / "ids.npz", allow_pickle=False) as saved:
        arrays = {k: saved[k] for k in saved.files}
    verify("geometry", arrays["geometry"])
    for pol in POLS:
        name = f"sparse_{pol}"
        if staging is None:
            values = extract(source, pol, arrays["geometry"])
        else:
            values = np.load(staging / f"{name}.npy", allow_pickle=False)
        verify(pol, values)
        arrays[name] = values

    # Neither output is installed until both channels pass their content checks.
    output = DATA / "staging"
    output.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=DATA) as tmp:
        folder = Path(tmp)
        for pol in POLS:
            np.save(folder / f"sparse_{pol}.npy", arrays[f"sparse_{pol}"], allow_pickle=False)
        np.savez(folder / "arrays.npz", **arrays)
        for path in folder.glob("*.npy"):
            path.replace(output / path.name)
        (folder / "arrays.npz").replace(DATA / "arrays.npz")
    print(f"Verified {N} paired TE and TM maps and prepared the CNN data in {DATA}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--source", type=Path, help="Downloaded directory containing aSiH/TE and aSiH/TM")
    inputs.add_argument("--staging", type=Path, help="Existing directory with sparse_TE.npy and sparse_TM.npy")
    args = parser.parse_args()
    prepare(args.source, args.staging)
