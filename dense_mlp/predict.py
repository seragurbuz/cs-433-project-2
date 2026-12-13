"""Predict optical transmission or infer dimensions from paired TE and TM scans."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from . import ARTIFACTS
from .inverse import recover
from .model import ANGLES, WAVES, build, encode_geometry
from .prepare import load_scan, split_ids, verify_array


CHECKPOINT = ARTIFACTS / "epoch_100.pt"
DIMS = ("period_nm", "width_nm", "height_nm")


def load_checkpoint(path, device):
    """Return the frozen model and the saved state containing its split and epoch."""
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    state = torch.load(path, weights_only=True, map_location="cpu")
    model = build().to(device)
    model.load_state_dict(state["weights"])
    return model.eval().requires_grad_(False), state


def reference_data(directory, state):
    """Return the checkpoint split, geometry rows in nm, and memory-mapped TE/TM arrays."""
    split = split_ids()
    for name, indices in split.items():
        np.testing.assert_array_equal(indices, state[name + "_ids"])
    geometry = np.load(directory / "geometry.npy", allow_pickle=False)
    verify_array(geometry, "geometry")
    maps = {p: np.load(directory / f"{p}.npy", mmap_mode="r", allow_pickle=False) for p in ("TE", "TM")}
    if any(m.shape != (len(geometry), len(WAVES), len(ANGLES)) or m.dtype != np.float32 for m in maps.values()):
        raise ValueError("Reference maps must be prepared float32 arrays of shape (5000, 301, 51).")
    return split, geometry, maps


def main():
    """Predict transmission at one point or recover a geometry from paired scan files."""
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--point", type=float, nargs=5,
                       metavar=("PERIOD_NM", "WIDTH_NM", "HEIGHT_NM", "WAVELENGTH_NM", "ANGLE_DEG"),
                       help="Predict TE/TM transmission at one coordinate. Only the checkpoint is needed.")
    modes.add_argument("--scans", type=Path, nargs=2, metavar=("TE_NPZ", "TM_NPZ"),
                       help="Fit the native TE and TM simulation files for one grating.")
    parser.add_argument("--data", type=Path, default=Path("data"), help="Prepared training reference library.")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    model, state = load_checkpoint(args.checkpoint, args.device)
    if args.point is not None:
        period, width, height, wave, angle = args.point
        if not all(map(math.isfinite, args.point)) or period <= 0 or not 0 < width < period or height <= 0:
            parser.error("Enter a positive period and height, a width between zero and period, and finite coordinates.")
        shape = torch.tensor([[period, width, height]], dtype=torch.float32, device=args.device)
        point = torch.tensor([[wave, math.radians(angle)]], dtype=torch.float32, device=args.device)
        with torch.inference_mode():
            te, tm = model(encode_geometry(shape), point)[0].tolist()
        result = {"TE": te, "TM": tm}
    else:
        split, geometry, maps = reference_data(args.data, state)
        train = split["train"]
        te_path, tm_path = args.scans
        # Native simulations contain geometry metadata. Use it only to check that the files form a pair.
        with np.load(te_path, allow_pickle=False) as scan:
            identity = scan["geometry"]
        query = {name: load_scan(path, name, identity)[None, :, :]
                 for name, path in (("TE", te_path), ("TM", tm_path))}
        estimates = recover(model, geometry[train], {p: m[train] for p, m in maps.items()}, query, args.device)
        result = dict(zip(DIMS, estimates[0].tolist(), strict=True))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
