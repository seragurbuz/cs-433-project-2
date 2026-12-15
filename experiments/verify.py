"""Recompute archived simulation scores without training or downloading any data."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .cnn_comparison.coverage.verify import main as check_coverage
from .cnn_comparison.released import verify as check_released
from .cnn_comparison.verify import verify as check_cnn_comparison
from .noise_augmentation.verify import main as check_noise
from .polarization.verify import main as check_polarization
from .resolution.predictions import BUNDLE, validate
from .shared.cv_split import fold_ids
from .shared.prepare import DATA, verify
from .sparse_cnn.ablation.score import verify as check_ablation
from .sparse_cnn.evaluate import NAMES, summarize


HERE = Path(__file__).resolve().parent


def check_dense_mlp(geometry):
    folder = HERE / "dense_mlp" / "artifacts"
    metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256((folder / "epoch_100.pt").read_bytes()).hexdigest()
    if digest != metrics["checkpoint_sha256"]:
        raise ValueError("Dense MLP checkpoint differs from the evaluated model")

    table = pd.read_csv(folder / "test_predictions.csv")
    with np.load(folder / "split.npz", allow_pickle=False) as splits:
        ids = np.concatenate([splits[key] for key in ("train", "val", "test")])
        np.testing.assert_array_equal(np.sort(ids), np.arange(len(geometry)))
        np.testing.assert_array_equal(table.geometry_id, splits["test"])
    truth = geometry[table.geometry_id]
    np.testing.assert_array_equal(table[[f"true_{d}_nm" for d in NAMES]], truth)
    pred = table[[f"epoch100_{d}_nm" for d in NAMES]].to_numpy()
    errors = np.abs(pred - truth)
    summary = metrics["geometry"]
    np.testing.assert_allclose(errors.mean(), summary["mean_mae_nm"])
    for limit in (5, 10, 20, 50):
        passed = errors.max(axis=1) <= limit
        np.testing.assert_equal(passed.sum(), summary[f"all_within_{limit}_count"])
    print(f"Dense MLP verified on {len(table)} gratings, MAE {errors.mean():.3f} nm.")


def check_sparse_cnn(geometry):
    folder = HERE / "sparse_cnn"
    table = pd.read_csv(folder / "predictions.csv")
    scores = pd.read_csv(folder / "summary.csv", dtype={"fold": str}).set_index(["model", "fold"])
    folds = list(fold_ids(len(geometry)))
    ids = np.concatenate([test for _, _, _, test in folds])
    np.testing.assert_array_equal(table.geometry_id, ids)
    np.testing.assert_array_equal(table.fold, np.repeat(np.arange(1, 6), 1000))
    truth = geometry[ids]
    np.testing.assert_array_equal(table[[f"true_{d}" for d in NAMES]], truth)

    def predictions(model):
        return table[[f"{model}_{d}" for d in NAMES]].to_numpy()

    ensemble = np.mean([predictions(f"sparse_{seed}") for seed in (71, 72, 73)], axis=0)
    np.testing.assert_allclose(predictions("cnn_average"), ensemble)
    models = ("old_cnn", "sparse_71", "sparse_72", "sparse_73", "cnn_average",
              "local", "average_with_local", "limited_local", "forward_reference")
    labels = ("all", "1", "2", "3", "4", "5")
    expected_rows = {(model, fold) for model in models for fold in labels}
    if not scores.index.is_unique or set(scores.index) != expected_rows:
        raise ValueError("Expected five folds and one pooled row for each sparse CNN comparison")
    for model in models:
        errors = np.abs(predictions(model) - truth)
        for fold in labels:
            subset = errors if fold == "all" else errors[table.fold == int(fold)]
            expected = scores.loc[(model, fold)]
            actual = summarize(fold, model, subset)
            np.testing.assert_allclose([actual[key] for key in expected.index], expected,
                                       atol=1e-8, err_msg=f"{model}, fold {fold}")
    print(f"Verified {len(models)} sparse-grid methods across {len(folds)} folds.")


def check_overlap(geometry):
    """Check which held-out cases and archived fits are shared across studies."""
    with np.load(HERE / "cnn_comparison/results/held_out.npz", allow_pickle=False) as cnn:
        # The CNN uses a different row order. Match physical geometries across tables.
        keys = set(map(tuple, cnn["truth"]))
        if not keys.issubset(map(tuple, geometry)):
            raise ValueError("The CNN comparison contains geometries outside the shared release")
    with np.load(HERE / "dense_mlp/artifacts/split.npz", allow_pickle=False) as split:
        common = keys.intersection(map(tuple, geometry[split["test"]]))
    np.testing.assert_equal(len(common), 45)

    layouts = {"default": "61x9", "wl31": "31x9", "ang5": "61x5",
               "wl21": "21x9", "ang3": "61x3", "both": "31x5"}
    with np.load(BUNDLE, allow_pickle=False) as sweep:
        for name, layout in layouts.items():
            with np.load(HERE / f"noise_augmentation/results/{name}.npz", allow_pickle=False) as noise:
                saved = sweep[f"vanilla__uniform_{layout}__s71"]
                np.testing.assert_array_equal(saved.astype(np.float32), noise["clean"][0],
                                              err_msg=f"Shared seed-71 run {layout} differs")
    print(f"Confirmed {len(common)} shared test geometries and {len(layouts)} reused sampling runs.")


def main():
    with np.load(DATA / "ids.npz", allow_pickle=False) as data:
        geometry = data["geometry"]
    verify("geometry", geometry)
    check_dense_mlp(geometry)
    check_cnn_comparison()
    check_released()
    check_coverage()
    check_sparse_cnn(geometry)
    check_ablation()
    validate(BUNDLE)
    check_noise()
    check_polarization(replay=False)
    check_overlap(geometry)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
