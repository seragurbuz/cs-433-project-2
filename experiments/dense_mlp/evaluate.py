"""Evaluate the final model on the 500 archived test IDs in their original order."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from . import DATA
from .inverse import recover
from .predict import CHECKPOINT, DIMS, load_checkpoint, reference_data


def geometry_metrics(predictions, truth):
    """Score matching [gratings, 3] geometry arrays in nm.

    A grating passes a tolerance when each of its three errors is within that limit.
    """
    if predictions.shape != truth.shape or not np.isfinite(predictions).all():
        raise ValueError("Invalid inverse predictions")
    errors = np.abs(predictions.astype(np.float64) - truth)
    return {
        "all_three_within_nm": {t: int((errors.max(axis=1) <= t).sum()) for t in (5, 10, 20, 50)},
        "mean_absolute_error_nm": dict(zip(DIMS, errors.mean(axis=0).tolist(), strict=True)),
        "overall_mae_nm": float(errors.mean()),
    }


def main():
    """Fit the archived test scans with training references and report geometry errors."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, help="Optional CSV of test predictions.")
    args = parser.parse_args()
    model, state = load_checkpoint(args.checkpoint, args.device)
    split, geometry, maps = reference_data(args.data, state)
    train, test = split["train"], split["test"]
    predictions = recover(model, geometry[train], {p: m[train] for p, m in maps.items()},
                          {p: m[test] for p, m in maps.items()}, args.device)
    print(json.dumps({
        "epoch": state["epoch"], "test_gratings": len(test),
        **geometry_metrics(predictions, geometry[test]),
    }, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["geometry_id", *["true_" + d for d in DIMS], *DIMS])
            for i, truth, estimated in zip(test, geometry[test], predictions, strict=True):
                writer.writerow([i, *truth, *estimated])


if __name__ == "__main__":
    main()
