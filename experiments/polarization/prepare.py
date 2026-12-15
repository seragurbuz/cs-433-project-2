"""Verify and prepare the dense and sparse maps for the polarization comparison."""
import argparse
import hashlib
from pathlib import Path

import numpy as np

from experiments.shared.prepare import AXES, N, POLS, REVISION, manifest, verify
from . import ARRAYS, IDS, ROOT

# Digests are for little-endian float32 values in row-major order without file headers.
DENSE_HASHES = {
    "TE": "d37dbfd2eeef54a603b88d9a1f05b6bfc71b6b61537c0ecd67c1ed93ded3318e",
    "TM": "9358f7adf588ea7a447d04f4110a7a47d39011724b6943158497e1d99ef1cb03",
}


def verify_dense(pol, values):
    if values.shape != (N, 301, 51) or values.dtype != np.dtype("<f4"):
        raise ValueError(f"Expected {N} dense 301 × 51 float32 maps for {pol}")
    if hashlib.sha256(np.ascontiguousarray(values)).hexdigest() != DENSE_HASHES[pol]:
        raise ValueError(f"{pol} differs from the training data for revision {REVISION}")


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
        return transmission[250:551, :51, zero], transmission[::10, ::10, zero].reshape(-1)


def extract(source, pol, geometry):
    paths = manifest(source / "aSiH" / pol)
    if paths.keys() != set(map(tuple, geometry)):
        raise ValueError(f"The {pol} manifest does not match the pinned geometry set")
    dense = np.empty((N, 301, 51), dtype="<f4")
    values = np.empty((N, 61 * 9), dtype="<f4")
    for i, shape in enumerate(geometry):
        dense[i], values[i] = read_scan(paths[tuple(shape)], pol, shape)
        if (i + 1) % 500 == 0:
            print(f"{pol} {i + 1}/{N}", flush=True)
    return dense, values


def prepare(source, staging):
    with np.load(IDS, allow_pickle=False) as saved:
        arrays = {k: saved[k] for k in saved.files}
    verify("geometry", arrays["geometry"])
    for pol in POLS:
        if staging is None:
            dense, sparse = extract(source, pol, arrays["geometry"])
        else:
            dense = np.load(staging / f"{pol}.npy", mmap_mode="r")
            sparse = np.load(staging / f"sparse_{pol}.npy", mmap_mode="r")
        verify_dense(pol, dense)
        verify(pol, sparse)
        arrays[pol] = dense
        arrays[f"sparse_{pol}"] = sparse
    ARRAYS.parent.mkdir(exist_ok=True)
    tmp = ARRAYS.with_suffix(".tmp.npz")
    np.savez(tmp, **arrays)
    tmp.replace(ARRAYS)
    print(f"Verified and prepared {N} TE and TM pairs.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--source", type=Path, default=ROOT / "Dataset",
                        help="Directory containing aSiH/TE and aSiH/TM (default: Dataset)")
    inputs.add_argument("--staging", type=Path, help="Folder with TE.npy, TM.npy, sparse_TE.npy and sparse_TM.npy")
    args = parser.parse_args()
    prepare(args.source, args.staging)
