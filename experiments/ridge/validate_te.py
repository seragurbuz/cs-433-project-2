"""Compare direct TE regressors across random geometry splits."""

import argparse
import json
from pathlib import Path

import numpy as np

from .data import split, training_data
from .compare_models import fit_cnn, summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("Dataset"))
    parser.add_argument("--limit", type=int, default=700, help="First N simulations (default 700)")
    parser.add_argument("--output", type=Path, default=Path("runs/ridge/te_validation"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if min(args.epochs, args.patience, args.batch_size, args.threads) < 1:
        parser.error("training options must be positive")

    transmission, reflection = (
        training_data(args.root, "TE", limit=args.limit, quantity=quantity)
        for quantity in ("T", "R")
    )
    for key in ("X", "index", "wavelengths", "angles"):
        np.testing.assert_array_equal(transmission[key], reflection[key])
    targets = transmission["X"]
    maps = np.stack((transmission["Y"][..., 0], reflection["Y"][..., 0]), axis=1)
    if len(targets) < 10 or not np.isfinite(maps).all() or not np.isfinite(targets).all():
        raise ValueError("Expected at least ten geometries with finite transmission and reflection data")
    split_data = dict(X=targets, Y=np.arange(len(targets)), index=transmission["index"])
    del transmission, reflection
    args.output.mkdir(parents=True, exist_ok=True)
    for seed in dict.fromkeys(args.seeds):
        args.seed = seed
        rows = tuple(part["Y"] for part in split(split_data, seed=seed))
        test = rows[2]
        predictions = {}
        for name, inputs in (("T0", maps[:, :1]), ("T0_R0", maps)):
            print(f"Seed {seed} | {name}", flush=True)
            checkpoint = args.output / f"seed{seed}_{name}.pt"
            predictions[name] = fit_cnn(inputs, targets, rows, args, checkpoint)["cnn"]
        predictions["mean"] = (predictions["T0"] + predictions["T0_R0"]) / 2

        metrics = {}
        for name, predicted in predictions.items():
            actual = targets[test]
            absolute = np.abs(predicted - actual)
            result = summarize(predicted, actual, 25)
            result["joint_count"] = {t: int((absolute <= t).all(axis=1).sum()) for t in (10, 25, 50)}
            metrics[name] = result
            print(f"Seed {seed} | {name}: MAE {np.round(result['mae_nm'], 2)} nm, "
                  f"joint counts {result['joint_count']}", flush=True)
        report = dict(seed=seed, test_indices=split_data["index"][test].tolist(),
                      targets_nm=targets[test].tolist(),
                      predictions_nm={key: values.tolist() for key, values in predictions.items()}, metrics=metrics)
        (args.output / f"seed{seed}.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
