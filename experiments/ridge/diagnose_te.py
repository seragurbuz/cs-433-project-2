"""Measure TE data scaling, spectral ambiguity and coordinate-channel regression."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .data import split, training_data
from .analyze_errors import predict_checkpoint
from .compare_models import fit_cnn, summarize
from .inverse_model import squared_distances


def coordinate_channels(wavelengths, angles):
    def unit_interval(axis):
        spread = np.ptp(axis)
        if spread == 0:
            return np.zeros_like(axis)
        return (axis - axis.min()) / spread

    lam, theta = np.meshgrid(unit_interval(wavelengths), unit_interval(angles), indexing="ij")
    reciprocal = np.broadcast_to(unit_interval(1 / wavelengths)[:, None], lam.shape)
    return np.stack((lam, theta, reciprocal)).astype(np.float32)


def neighbor_diagnostic(maps, targets, indices, train, test, output):
    training = maps[train].reshape(len(train), -1).astype(np.float64)
    observed = maps[test].reshape(len(test), -1).astype(np.float64)
    distances = squared_distances(observed, training)
    nearest = distances.argmin(axis=1)
    rmse = np.sqrt(distances[np.arange(len(test)), nearest] / training.shape[1])
    geometry_error = np.abs(targets[test] - targets[train[nearest]])
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["test_geometry", "nearest_train_geometry", "signal_rmse", "P_gap_nm", "w_gap_nm", "h_gap_nm"])
        writer.writerows(zip(indices[test], indices[train[nearest]], rmse, *geometry_error.T))
    return {str(t): {"nearby": int((rmse <= t).sum()),
                     "nearby_with_height_gap_ge_100_nm": int(((rmse <= t) & (geometry_error[:, 2] >= 100)).sum())}
            for t in (0.01, 0.02, 0.05)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("Dataset"))
    parser.add_argument("--limit", type=int, default=700, help="First N simulations (default 700)")
    parser.add_argument("--reference", type=Path, default=Path("runs/ridge/te_validation"))
    parser.add_argument("--output", type=Path, default=Path("runs/ridge/te_diagnostics"))
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    import torch

    torch.set_num_threads(args.threads)
    previous = json.loads((args.reference / f"seed{args.seed}.json").read_text(encoding="utf-8"))
    data = training_data(args.root, "TE", limit=args.limit)
    targets, indices = data["X"], data["index"]
    maps = data["Y"][..., 0][:, None]
    split_data = dict(X=targets, Y=np.arange(len(targets)), index=indices)
    train, val, test = (part["Y"] for part in split(split_data, seed=args.seed))
    np.testing.assert_array_equal(indices[test], previous["test_indices"])
    np.testing.assert_array_equal(targets[test], previous["targets_nm"])
    args.output.mkdir(parents=True, exist_ok=True)
    report = {"test_indices": indices[test].tolist(), "results": {}, "nearest_spectrum": {}}
    report["nearest_spectrum"]["T0"] = neighbor_diagnostic(maps, targets, indices, train, test,
                                                          args.output / "nearest_T0.csv")
    reflection = training_data(args.root, "TE", limit=args.limit, quantity="R")
    for key in ("index", "X", "wavelengths", "angles"):
        np.testing.assert_array_equal(data[key], reflection[key])
    paired = np.concatenate((maps, reflection["Y"][..., 0][:, None]), axis=1)
    report["nearest_spectrum"]["T0_R0"] = neighbor_diagnostic(paired, targets, indices, train, test,
                                                             args.output / "nearest_T0_R0.csv")
    del paired, reflection
    print("Nearest spectra:", report["nearest_spectrum"], flush=True)

    def record(name, count, predicted):
        summary = summarize(predicted, targets[test], 25)
        summary["training_geometries"] = count
        summary["predictions_nm"] = predicted.tolist()
        summary["joint_within_50_nm"] = int((np.abs(predicted - targets[test]) <= 50).all(axis=1).sum())
        report["results"][name] = summary
        (args.output / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"{name}: {count} geometries, test MAE {np.round(summary['mae_nm'], 2)} nm, "
              f"joint ±50 nm {summary['joint_within_50_nm']}/{len(test)}", flush=True)

    original_predictions = np.array(previous["predictions_nm"]["T0"])
    record("T0_100pct", len(train), original_predictions)
    for percent in (25, 50):
        subset = train[:len(train) * percent // 100]
        name = f"T0_{percent}pct"
        print(f"Training {name}", flush=True)
        result = fit_cnn(maps, targets, (subset, val, test), args, args.output / f"{name}.pt")
        record(name, len(subset), result["cnn"])

    coords = coordinate_channels(data["wavelengths"], data["angles"])
    path = args.output / "T0_coordinates.pt"
    print("Training T0 with wavelength, angle and reciprocal-wavelength coordinates", flush=True)
    result = fit_cnn(maps, targets, (train, val, test), args, path, coordinates=coords)["cnn"]
    reloaded = predict_checkpoint(path, maps[test], args.batch_size)
    np.testing.assert_allclose(reloaded, result, atol=0.01)
    record("T0_coordinates", len(train), result)


if __name__ == "__main__":
    main()
