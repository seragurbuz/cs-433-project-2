"""Score clean held-out geometry predictions for the vanilla CNN sampling study."""

import argparse
import csv
import json
from pathlib import Path
from statistics import NormalDist

import numpy as np
import torch

from .train import HERE, REPO, fold_ids, indices, run_path

DIMENSIONS = ("period", "width", "height")
TOLERANCE = 20.0
TARGET = 0.90


def wilson(successes, total):
    """95% Wilson score interval for a grating's marginal pass probability."""
    z = NormalDist().inv_cdf(0.975)
    p = successes / total
    scale = 1 + z**2 / total
    center = (p + z**2 / (2 * total)) / scale
    radius = z * np.sqrt(p * (1 - p) / total + z**2 / (4 * total**2)) / scale
    return [float(center - radius), float(center + radius)]


def measure(errors):
    successes = int(np.all(errors <= TOLERANCE, axis=1).sum())
    total = len(errors)
    return {
        "n": total,
        "joint_pass": successes,
        "joint_rate": successes / total,
        "joint_wilson_95": wilson(successes, total),
        "mae_nm": float(errors.mean()),
        "dimension_mae_nm": dict(zip(DIMENSIONS, errors.mean(axis=0).tolist())),
    }


def verify_split(expected):
    train, val, test = expected
    if (len(train), len(val), len(test)) != (3900, 100, 1000):
        raise ValueError("Unexpected geometry counts in reference split")
    np.testing.assert_array_equal(np.sort(np.concatenate(expected)), np.arange(5000))


def load_errors(path, fold, expected, truth, nw, na, partial, *, seed=71):
    """Return None only when a partial run has not finished writing its fold."""
    test_file = path / "test.csv"
    needed = [test_file, path / "best.pt", path / "history.csv", path / "val.csv"]
    if partial and not all(file.is_file() for file in needed):
        return None
    train, val, test = expected
    with test_file.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if partial and (
        len(rows) < len(test) or any(value is None for value in rows[-1].values())
    ):
        return None
    if len(rows) != len(test) or any(int(row["fold"]) != fold for row in rows):
        raise ValueError(f"Incomplete or incorrectly labeled test rows in {path}")
    np.testing.assert_array_equal([int(row["geometry_id"]) for row in rows], test)
    predictions = np.asarray(
        [[float(row[name]) for name in DIMENSIONS] for row in rows]
    )
    if not np.isfinite(predictions).all():
        raise ValueError(f"Nonfinite geometry predictions in {test_file}")
    with (path / "val.csv").open(newline="") as stream:
        val_rows = list(csv.DictReader(stream))
    np.testing.assert_array_equal([int(row["geometry_id"]) for row in val_rows], val)
    if any(int(row["fold"]) != fold for row in val_rows):
        raise ValueError(f"Invalid validation fold in {path}")
    with (path / "history.csv").open(newline="") as stream:
        history = list(csv.DictReader(stream))
    state = torch.load(path / "best.pt", map_location="cpu", weights_only=True)
    for key, indexes in zip(("train_ids", "val_ids", "test_ids"), (train, val, test)):
        np.testing.assert_array_equal(state[key].numpy(), indexes)
    settings = state["settings"]
    for key, required in dict(
        seed=seed, width=48, epochs=250, lr=0.0018, noise=0.006
    ).items():
        if settings[key] != required:
            raise ValueError(f"Unexpected {key} in {path}")
    if list(state["centers"][0].shape) != [nw, 2 * na] or state["channels"] != [2 * na]:
        raise ValueError(f"Input shape differs from {nw} by {na} in {path}")
    val_losses = np.asarray([float(row["val_mae"]) for row in history])
    epochs = np.asarray([int(row["epoch"]) for row in history])
    np.testing.assert_array_equal(epochs, np.arange(10, settings["epochs"] + 1, 10))
    if (
        not np.isfinite(val_losses).all()
        or int(epochs[val_losses.argmin()]) != state["epoch"]
    ):
        raise ValueError(
            f"Checkpoint does not correspond to best validation epoch in {path}"
        )
    return np.abs(predictions - truth[test])


def score_grid(nw, na, truth, splits, partial, *, seed=71):
    wave = indices(nw, 61)
    angle = indices(na, 9)
    folds = {}
    all_errors = []
    for fold, train, val, test in splits:
        errors = load_errors(
            run_path(nw, na, fold, seed=seed), fold, (train, val, test), truth, nw, na, partial, seed=seed
        )
        if errors is not None:
            folds[str(fold)] = measure(errors)
            all_errors.append(errors)
    grid = {
        "wavelength_count": nw,
        "angle_count": na,
        "readings": 2 * nw * na,
        "wavelength_indices": wave.tolist(),
        "angle_indices": angle.tolist(),
        "wavelength_nm": (500 + 20 * wave).tolist(),
        "angle_deg": (10 * angle).tolist(),
        "folds": folds,
        "complete": len(folds) == len(splits),
    }
    if all_errors:
        grid.update(measure(np.concatenate(all_errors)))
        grid["minimum_fold_rate"] = min(row["joint_rate"] for row in folds.values())
    return grid


def compact(grid):
    return {
        k: grid[k]
        for k in (
            "wavelength_count",
            "angle_count",
            "readings",
            "joint_pass",
            "joint_rate",
            "joint_wilson_95",
            "minimum_fold_rate",
            "mae_nm",
        )
    }


def cheapest(grids):
    if not grids:
        return []
    n = min(grid["readings"] for grid in grids)
    return [compact(grid) for grid in grids if grid["readings"] == n]


def summarize(grids):
    passing = [
        grid for grid in grids if grid["complete"] and grid["joint_rate"] >= TARGET
    ]
    frontier = []
    for point in passing:
        w, a = point["wavelength_count"], point["angle_count"]
        if not any(
            (x["wavelength_count"] <= w and x["angle_count"] <= a and x is not point)
            for x in passing
        ):
            frontier.append(compact(point))
    angles = sorted({grid["angle_count"] for grid in grids})
    return {
        "minimum_readings_passing": cheapest(passing),
        "minimum_readings_with_95_lower_bound_at_target": cheapest(
            [grid for grid in passing if grid["joint_wilson_95"][0] >= TARGET]
        ),
        "minimum_readings_with_every_fold_at_target": cheapest(
            [grid for grid in passing if grid["minimum_fold_rate"] >= TARGET]
        ),
        "passing_frontier_wavelength_count_and_angle_count": frontier,
        "minimum_passing_by_angle_count": {
            str(a): cheapest([grid for grid in passing if grid["angle_count"] == a])
            for a in angles
        },
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--partial",
        action="store_true",
        help="Print progress and scores for completed grids without saving a report.",
    )
    cli.add_argument("--protocol", type=Path, default=HERE / "protocol.json")
    cli.add_argument("--output", type=Path, default=HERE / "results.json")
    args = cli.parse_args()
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    counts = [tuple(x) for x in protocol["grids"]]
    if not counts or len(set(counts)) != len(counts):
        raise ValueError("Expected a nonempty list of distinct sampling grids")
    with np.load(REPO / "expanded_study/data/ids.npz", allow_pickle=False) as data:
        truth = data["geometry"].astype(np.float64)
    if (
        truth.shape != (5000, 3)
        or not np.isfinite(truth).all()
        or len(np.unique(truth, axis=0)) != len(truth)
    ):
        raise ValueError("Expected 5,000 unique finite geometry triples")
    splits = list(fold_ids(len(truth)))
    for fold, train, val, test in splits:
        verify_split((train, val, test))
    np.testing.assert_array_equal(
        np.sort(np.concatenate([x[3] for x in splits])), np.arange(len(truth))
    )
    grids = [score_grid(w, a, truth, splits, args.partial) for w, a in counts]
    grids.sort(key=lambda g: (g["readings"], g["angle_count"]))
    for grid in grids:
        label = f'{grid["wavelength_count"]}x{grid["angle_count"]}'
        if grid["folds"]:
            print(
                f'{label:>6} {grid["readings"]:4} readings   {grid["joint_pass"]}/{grid["n"]} '
                f'({grid["joint_rate"]:.2%})   {len(grid["folds"])}/5 folds'
            )
    summary = summarize(grids)
    print(
        "Lowest passing readings among completed grids:",
        summary["minimum_readings_passing"],
    )
    if args.partial:
        return
    report = {
        "joint_criterion": "absolute error <= 20 nm in period, width and height for the same grating",
        "target_joint_rate": TARGET,
        "grids_tested": len(grids),
        "uncertainty": (
            "Per-grid Wilson 95% intervals describe geometry-level test variability with fits held fixed. "
            "They omit retraining uncertainty and adjustment for comparing multiple grids."
        ),
        "protocol": protocol,
        "summary": summary,
        "grids": grids,
    }
    temp = args.output.with_suffix(args.output.suffix + ".tmp")
    temp.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    temp.replace(args.output)


if __name__ == "__main__":
    main()
