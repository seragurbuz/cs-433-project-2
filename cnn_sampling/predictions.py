"""Build or verify the held-out predictions bundle. Rows are ordered by geometry ID."""

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from expanded_study.cv_split import fold_ids
from expanded_study.prepare import verify


HERE = Path(__file__).resolve().parent
BUNDLE = HERE / "held_out_predictions.npz"
DIMENSIONS = ("period", "width", "height")


def prediction_key(layout, seed, target_nm=None):
    recipe = "vanilla" if target_nm is None else f"t{target_nm}"
    return f"{recipe}__{layout}__s{seed}"


def reports():
    for filename in ("tolerance_results.json", "strict_training/results.json"):
        yield from json.loads((HERE / filename).read_text(encoding="utf-8"))["runs"]


def reference_arrays():
    with np.load(HERE.parent / "expanded_study/data/ids.npz", allow_pickle=False) as data:
        truth = data["geometry"]
    verify("geometry", truth)
    folds = np.zeros(len(truth), dtype=np.uint8)
    for fold, _, _, test in fold_ids(len(truth)):
        folds[test] = fold
    return dict(geometry_id=np.arange(len(truth)), fold=folds, truth_nm=truth,
                dimensions=np.asarray(DIMENSIONS))


def fold_directory(row, fold):
    # The trainers define the same output paths for scoring and rebuilding the bundle.
    from .train import run_path as uniform_path
    from .placements.train import run_path as placement_path
    from .strict_training.train import run_path as strict_path

    name, seed = row["layout"], row["seed"]
    if "train_target_nm" in row:
        return strict_path(name, row["train_target_nm"], seed, fold)
    if name.startswith("uniform_"):
        return uniform_path(row["wavelength_count"], row["angle_count"], fold, seed=seed)
    return placement_path(name, seed, fold)


def read_predictions(row, splits):
    pred = np.empty((row["n"], len(DIMENSIONS)), dtype=np.float64)
    for fold, _, _, test in splits:
        with (fold_directory(row, fold) / "test.csv").open(encoding="utf-8", newline="") as stream:
            if stream.readline().strip().split(",") != ["fold", "geometry_id", *DIMENSIONS]:
                raise ValueError("Unexpected test prediction columns")
            values = np.loadtxt(stream, delimiter=",", dtype=np.float64)
        np.testing.assert_array_equal(values[:, 0], np.full(len(test), fold))
        np.testing.assert_array_equal(values[:, 1], test)
        pred[test] = values[:, 2:]
    return pred


def validate(path):
    metadata = reference_arrays()
    truth = metadata["truth_nm"]
    expected = set(metadata)
    with np.load(path, allow_pickle=False) as bundle:
        for key, value in metadata.items():
            np.testing.assert_array_equal(bundle[key], value)
        for row in reports():
            name, seed, target = row["layout"], row["seed"], row.get("train_target_nm")
            key = prediction_key(name, seed, target)
            if key in expected:
                raise ValueError(f"Duplicate prediction set {key}")
            expected.add(key)
            pred = bundle[key]
            if (pred.shape != truth.shape or pred.dtype != np.float64 or
                    not np.isfinite(pred).all() or row["n"] != len(truth)):
                raise ValueError(f"Invalid predicted dimensions for {key}")
            errors = np.abs(pred - truth)
            worst = errors.max(axis=1)
            required = int(np.ceil(.9 * len(worst)))
            np.testing.assert_equal(np.sort(worst)[required - 1], row["tolerance_for_90pct_nm"])
            if target is not None:
                baseline = np.abs(bundle[prediction_key(name, seed)] - truth).max(axis=1)
                np.testing.assert_allclose(errors.mean(), row["targeted_mae_nm"], rtol=1e-12)
            for cutoff in ("5", "10", "20"):
                t = int(cutoff)
                passed = worst <= t
                if target is None:
                    np.testing.assert_equal(passed.sum(), row["joint_pass"][cutoff])
                    np.testing.assert_array_equal((errors <= t).sum(axis=0),
                        [row["individual_pass"][cutoff][dim] for dim in DIMENSIONS])
                else:
                    old = baseline <= t
                    scores = row["scores"][cutoff]
                    np.testing.assert_array_equal(
                        [old.sum(), passed.sum(), (~old & passed).sum(), (old & ~passed).sum()],
                        [scores[k] for k in ("vanilla_pass", "targeted_pass", "gained", "lost")])
        if set(bundle.files) != expected:
            raise ValueError("Archive includes unregistered arrays")
    print(f"Verified {len(expected) - len(metadata)} prediction sets of {len(truth)} gratings.")


def build():
    arrays = reference_arrays()
    splits = list(fold_ids(len(arrays["truth_nm"])))
    for row in reports():
        key = prediction_key(row["layout"], row["seed"], row.get("train_target_nm"))
        arrays[key] = read_predictions(row, splits)
    with NamedTemporaryFile(dir=HERE, suffix=".npz", delete=False) as output:
        temporary = Path(output.name)
    try:
        np.savez_compressed(temporary, **arrays)
        validate(temporary)
        temporary.replace(BUNDLE)
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true", help="Rebuild from the saved fold test CSVs.")
    if parser.parse_args().build:
        build()
    else:
        validate(BUNDLE)
