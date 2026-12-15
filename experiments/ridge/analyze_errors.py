"""Inspect held-out CNN errors and test adding TE reflection or weighting height."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .data import split, training_data
from .compare_models import build_cnn, fit_cnn, load_paired_maps, summarize


PARAMETERS = ("P", "w", "h")
TOLERANCES = (10, 25, 50)


def predict_checkpoint(path, maps, batch_size):
    import torch

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = build_cnn(checkpoint["channels"], wavelength_stride=checkpoint.get("wavelength_stride", 2))
    model = model.to(memory_format=torch.channels_last)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    batches = torch.from_numpy(maps).split(batch_size)
    coordinates = checkpoint.get("coordinates")
    with torch.inference_mode():
        outputs = []
        for batch in batches:
            if coordinates is not None:
                batch = torch.cat((batch, coordinates.expand(len(batch), -1, -1, -1)), dim=1)
            outputs.append(model(batch.contiguous(memory_format=torch.channels_last)))
        scaled = torch.cat(outputs).numpy()
    return scaled * np.array(checkpoint["target_scale"]) + np.array(checkpoint["target_mean"])


def write_diagnostics(output, indices, targets, predictions):
    import matplotlib.pyplot as plt

    summary = {}
    fig, axes = plt.subplots(len(predictions), 3, figsize=(12, 3 * len(predictions)),
                             squeeze=False, layout="constrained")
    with (output / "predictions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["model", "geometry_index", *[f"true_{p}_nm" for p in PARAMETERS],
                         *[f"predicted_{p}_nm" for p in PARAMETERS], *[f"signed_error_{p}_nm" for p in PARAMETERS]])
        for row, (name, predicted) in enumerate(predictions.items()):
            errors = predicted - targets
            writer.writerows([name, index, *actual, *estimate, *error]
                             for index, actual, estimate, error in zip(indices, targets, predicted, errors))
            results = summarize(predicted, targets, 25)
            results["joint_within_tolerance_count"] = {
                t: int(np.all(np.abs(errors) <= t, axis=1).sum()) for t in TOLERANCES
            }
            results["ranges"] = {}
            for column, param in enumerate(PARAMETERS):
                actual, error = targets[:, column], errors[:, column]
                groups = np.array_split(np.argsort(actual, kind="stable"), min(4, len(actual)))
                results["ranges"][param] = [dict(min_nm=float(actual[g].min()), max_nm=float(actual[g].max()),
                                                count=len(g), bias_nm=float(error[g].mean()),
                                                mae_nm=float(np.abs(error[g]).mean())) for g in groups]
                axis = axes[row, column]
                axis.scatter(actual, error, s=15, alpha=0.65)
                axis.axhline(0, color="0.25", linewidth=1)
                axis.axhspan(-25, 25, alpha=0.08, color="tab:blue")
                for group in groups:
                    axis.hlines(error[group].mean(), actual[group].min(), actual[group].max(),
                                color="tab:orange", linewidth=2)
                axis.set(xlabel=f"True {param} (nm)", title=name)
                if column == 0:
                    axis.set_ylabel("Prediction − truth (nm)")
            summary[name] = results
    fig.savefig(output / "signed_errors.png", dpi=150)
    plt.close(fig)
    (output / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    for name, results in summary.items():
        print(f"{name}: MAE {np.round(results['mae_nm'], 2)} nm, "
              f"joint tolerance counts {results['joint_within_tolerance_count']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("Dataset"))
    parser.add_argument("--limit", type=int, default=700, help="First N simulations (default 700)")
    parser.add_argument("--checkpoints", type=Path, default=Path("runs/ridge/comparison"))
    parser.add_argument("--output", type=Path, default=Path("runs/ridge/error_analysis"))
    parser.add_argument("--experiment", choices=("reflection", "height-weight", "wavelength-resolution"),
                        action="append", default=[])
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if min(args.epochs, args.patience, args.batch_size, args.threads) < 1:
        parser.error("training options must be positive")

    import torch

    torch.set_num_threads(args.threads)
    original = json.loads((args.checkpoints / "cnn_results.json").read_text(encoding="utf-8"))
    args.seed = original["seed"]
    maps, targets, indices = load_paired_maps(args.root, args.limit)
    data = dict(X=targets, Y=np.arange(len(targets)), index=indices)
    rows = tuple(part["Y"] for part in split(data, seed=args.seed))
    test = rows[2]
    np.testing.assert_array_equal(indices[test], original["test_indices"])
    args.output.mkdir(parents=True, exist_ok=True)
    predictions = {}
    for name, suffix, channels in (("TE T0", "te", slice(0, 1)), ("TM T0", "tm", slice(1, 2)),
                                  ("TE + TM T0", "te_tm", slice(None))):
        predicted = predict_checkpoint(args.checkpoints / f"cnn_{suffix}.pt", maps[test, channels], args.batch_size)
        stored_name = {"te": "TE", "tm": "TM", "te_tm": "TE+TM"}[suffix]
        mae = np.abs(predicted - targets[test]).mean(axis=0)
        np.testing.assert_allclose(mae, original["metrics"][stored_name]["cnn"]["mae_nm"], atol=0.05)
        predictions[name] = predicted

    te_maps = maps[:, :1].copy()
    del maps
    if "reflection" in args.experiment:
        reflection = training_data(args.root, "TE", limit=args.limit, quantity="R")
        rows_by_index = {index: row for row, index in enumerate(reflection["index"])}
        matched = [rows_by_index[index] for index in indices]
        np.testing.assert_array_equal(reflection["X"][matched], targets)
        inputs = np.stack((te_maps[:, 0], reflection["Y"][matched, ..., 0]), axis=1)
        del reflection
        print("Training TE T0 + R0", flush=True)
        predictions["TE T0 + R0"] = fit_cnn(inputs, targets, rows, args, args.output / "cnn_te_t0_r0.pt")["cnn"]
        del inputs
    if "height-weight" in args.experiment:
        print("Training TE T0 with double height loss weight", flush=True)
        predictions["TE T0 (2x height loss)"] = fit_cnn(te_maps, targets, rows, args,
                                                        args.output / "cnn_te_height_weighted.pt", height_weight=2)["cnn"]
    if "wavelength-resolution" in args.experiment:
        print("Training TE T0 without wavelength subsampling in the first convolution", flush=True)
        predictions["TE T0 (wavelength stride 1)"] = fit_cnn(
            te_maps, targets, rows, args, args.output / "cnn_te_wavelength_stride1.pt", wavelength_stride=1
        )["cnn"]
    write_diagnostics(args.output, indices[test], targets[test], predictions)


if __name__ == "__main__":
    main()
