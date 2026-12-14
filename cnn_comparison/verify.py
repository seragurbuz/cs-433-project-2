"""Check the saved CNN predictions, metrics and paired intervals using NumPy alone."""

import argparse
import csv
from pathlib import Path

import numpy as np

DEFAULT_RESULTS = Path(__file__).resolve().parents[1] / "results"
SEEDS = (72, 71, 73)  # Preserve summation order for float32 ensembles.
AXES = ("wave", "angle")
SINGLE_MODELS = {"main_2d", "wave_64", "angle_64", "angle_51", "both_64"}
MODELS = SINGLE_MODELS | {
    "wave_avg",
    "angle_avg",
    "both_avg",
    *(f"{axis}_seed{seed}" for axis in AXES for seed in SEEDS),
}
METRICS = ("mae_nm", "period_nm", "width_nm", "height_nm", "joint_5_pct", "joint_10_pct", "joint_20_pct")
PAIRS = (
    ("wave_64", "angle_64"),
    ("wave_64", "angle_51"),
    ("main_2d", "angle_64"),
    ("wave_64", "both_64"),
    ("wave_avg", "angle_avg"),
    ("wave_avg", "both_avg"),
)


def load_predictions(path):
    with np.load(path, allow_pickle=False) as data:
        np.testing.assert_array_equal(data["ids"], np.random.default_rng(0).permutation(5000)[:500])
        truth = data["truth"]
        if truth.shape != (500, 3) or len(np.unique(truth, axis=0)) != 500:
            raise ValueError("Expected 500 distinct period, width and height triples")
        p, w, h = truth.T
        if not np.all(
            (p >= 200)
            & (p <= 1000)
            & (h >= 100)
            & (h <= 1200)
            & (w >= 60)
            & (p - w >= 60)
            & (w >= 0.2 * p)
            & (w <= 0.8 * p)
        ):
            raise ValueError("Grating dimensions outside the simulation range")
        single_only = set(data.files) == SINGLE_MODELS | {"ids", "truth"}
        models = SINGLE_MODELS if single_only and path.parent.resolve() != DEFAULT_RESULTS else MODELS
        missing_or_extra = set(data.files) ^ (models | {"ids", "truth"})
        if missing_or_extra:
            raise ValueError(f"Unexpected or missing arrays {sorted(missing_or_extra)}")
        pred = {key: data[key] for key in models}
    for name, values in pred.items():
        if values.shape != (11, 500, 3) or not np.isfinite(values).all():
            raise ValueError(f"Invalid predictions for {name}")
    if not single_only:
        for axis in AXES:
            members = [pred[f"{axis}_seed{s}"] for s in SEEDS]
            np.testing.assert_array_equal(pred[f"{axis}_avg"], np.mean(members, axis=0))
    for group in (("64",) if single_only else ("64", "avg")):
        mixed = (pred[f"wave_{group}"] + pred[f"angle_{group}"]) / 2
        np.testing.assert_array_equal(pred[f"both_{group}"], mixed)
    return truth, pred


def per_grating(pred, truth):
    """Collapse repeated draws per grating before bootstrapping the test set."""
    errors = np.abs(pred - truth)
    joint = [100 * np.all(errors <= t, axis=2).mean(axis=0) for t in (5, 10, 20)]
    return np.column_stack((errors.mean(axis=(0, 2)), errors.mean(axis=0), *joint))


def check_csv(path, keys, columns, expected):
    remaining = set(expected)
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != [*keys, *columns]:
            raise ValueError(f"Unexpected columns in {path.name}")
        for row in reader:
            key = tuple(row[k] for k in keys)
            if key not in remaining or None in row:
                raise ValueError(f"Unexpected or repeated row in {path.name} {key}")
            remaining.remove(key)
            actual = [float(row[c]) for c in columns]
            np.testing.assert_allclose(actual, expected[key], atol=1e-7, rtol=0, err_msg=str(key))
    if remaining:
        raise ValueError(f"Missing rows in {path.name} {sorted(remaining)}")


def verify(results=DEFAULT_RESULTS):
    truth, predictions = load_predictions(results / "held_out.npz")
    means, paired = {}, {}
    samples = np.random.default_rng(312).integers(0, 500, size=(10000, 500))
    contrasts = {"mae_nm": 0, "height_nm": 3, "joint_10_pp": 5, "joint_20_pp": 6}
    for condition, draws in (("clean", slice(0, 1)), ("bench", slice(1, 11))):
        scores = {name: per_grating(p[draws], truth) for name, p in predictions.items()}
        for name, values in scores.items():
            means[name, condition] = values.mean(axis=0)
        for first, second in PAIRS:
            if first not in scores or second not in scores:
                continue
            diff = scores[second] - scores[first]
            for label, index in contrasts.items():
                d = diff[:, index]
                low, high = np.quantile(d[samples].mean(axis=1), [0.025, 0.975])
                paired[condition, first, second, label] = [d.mean(), low, high]
    check_csv(results / "metrics.csv", ("model", "input"), METRICS, means)
    check_csv(
        results / "paired.csv", ("input", "a", "b", "metric"), ("b_minus_a", "ci_low", "ci_high"), paired
    )
    print(
        f"Verified {len(means)} metric rows and {len(paired)} paired intervals on 500 held-out gratings."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results",
        type=Path,
        default=DEFAULT_RESULTS,
        help="Folder containing the NPZ and both CSV files",
    )
    verify(parser.parse_args().results)
