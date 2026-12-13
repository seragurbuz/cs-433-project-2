"""Replay the archived forward models or train them again in a separate directory."""
import argparse
import csv
import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from .cv_split import fold_ids
from .model import STEPS, OnePolarization, fit
from .inverse import query_distances, closest, solve

ROOT = Path(__file__).resolve().parent
WAVES = np.arange(1000, 1601, 2)
ANGLES = np.arange(51)
POLS = ("TE", "TM")


def checkpoint_name(number, shapes):
    digest = hashlib.sha256(np.ascontiguousarray(shapes).tobytes()).hexdigest()[:12]
    fold = f"fold{number}_" if number else ""
    return f"forward_mlp_{fold}{digest}_{STEPS}.pt"


def evaluate(model, data, test, maps, equal, device):
    # For the budget control, paired scans get half the wavelengths per polarization.
    dense = np.rint(np.linspace(0, len(WAVES)-1, 300)).astype(int)
    sparse = dense[np.rint(np.linspace(0, len(dense)-1, 150)).astype(int)]
    for channel in (*POLS, "BOTH"):
        pols = POLS if channel == "BOTH" else (channel,)
        idx = (sparse if channel == "BOTH" else dense) if equal else np.arange(len(WAVES))
        if equal and len(np.unique(idx)) * len(ANGLES) * len(pols) != 15300:
            raise ValueError("Unexpected sample count")
        queries = {p: maps[p][test[:, None], idx] for p in pols}
        distances = sum(query_distances(data.train_maps[p][:, idx], queries[p]) for p in pols)
        observable = model
        if channel != "BOTH":
            observable = OnePolarization(model, POLS.index(channel))
            queries = {p: queries[channel] for p in POLS}
        observed = SimpleNamespace(train_y=data.train_y, query_maps=queries,
                                   wavelengths=WAVES[idx], angles=ANGLES)
        estimates = solve(observable, observed, device, closest(distances))
        if estimates.shape != (len(test), 3) or not np.isfinite(estimates).all():
            raise ValueError("Invalid estimates")
        for gid, estimate in zip(test, estimates, strict=True):
            yield channel, gid, *map(float, estimate)


def run(equal, retrain, weights, device):
    with np.load(ROOT / "data/arrays.npz") as arrays:
        geometry = arrays["geometry"]
        maps = {p: arrays[p] for p in POLS}
        splits = ([(0, arrays["train_large"], arrays["val"], arrays["test"])] if equal
                  else fold_ids(len(geometry)))
    out = ROOT / "replay"
    out.mkdir(exist_ok=True)
    method = "equal_readings" if equal else "forward_mlp"
    path = out / ("equal_readings.csv" if equal else "whole_forward.csv")
    with path.with_suffix(".tmp").open("w", newline="") as f:
        writer = csv.writer(f)
        prefix = [] if equal else ["fold"]
        writer.writerow([*prefix, "method", "train_size", "channel", "geometry_id", "period", "width", "height"])
        for number, train, val, test in splits:
            if np.intersect1d(train, test).size or np.intersect1d(val, test).size:
                raise ValueError("Training or validation split overlaps test")
            data = SimpleNamespace(train_ids=train, train_y=geometry[train],
                                   train_maps={p: maps[p][train] for p in POLS},
                                   wavelengths=WAVES, angles=ANGLES)
            weight = weights / checkpoint_name(number, data.train_y)
            if not retrain and not weight.is_file():
                raise FileNotFoundError(weight)
            model = fit(weight, data, device)
            prefix = [] if equal else [number]
            for row in evaluate(model, data, test, maps, equal, device):
                writer.writerow([*prefix, method, len(train), *row])
            print(f"{method} fold {number} completed", flush=True)
    path.with_suffix(".tmp").replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retrain", action="store_true", help="Train or resume under replay/weights")
    parser.add_argument("--study", choices=("both", "whole", "equal"), default="both")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights = ROOT / ("replay/weights" if args.retrain else "weights")
    for equal in (False, True):
        if args.study in ("both", "equal" if equal else "whole"):
            run(equal, args.retrain, weights, device)
