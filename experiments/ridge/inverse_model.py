"""Train a kernel ridge model to infer a-Si:H ridge geometry from T0."""

import argparse
from pathlib import Path

import numpy as np

from .data import split, training_data


def squared_distances(features, reference):
    """Pairwise squared Euclidean distances without a 3D temporary array."""
    feature_norms = np.einsum("ij,ij->i", features, features)
    reference_norms = np.einsum("ij,ij->i", reference, reference)
    distances = feature_norms[:, None] + reference_norms - 2 * (features @ reference.T)
    return np.maximum(distances, 0).astype(np.float64)


def select_model(train_features, train_targets, val_features, val_targets):
    train_distances = squared_distances(train_features, train_features)
    np.fill_diagonal(train_distances, 0)
    val_distances = squared_distances(val_features, train_features)
    positive_distances = train_distances[train_distances > 0]
    if positive_distances.size == 0:
        raise ValueError("Training requires distinct transmission maps")

    typical_distance = np.median(positive_distances)
    target_mean = train_targets.mean(axis=0)
    target_scale = train_targets.std(axis=0)
    target_scale[target_scale == 0] = 1
    best_error = np.inf
    for multiplier in (0.25, 1.0, 4.0):
        bandwidth = multiplier * typical_distance
        train_kernel = np.exp(-train_distances / bandwidth)
        val_kernel = np.exp(-val_distances / bandwidth)
        for penalty in (0.0001, 0.01, 0.1, 1.0):
            weights = np.linalg.solve(train_kernel + penalty * np.eye(len(train_kernel)),
                                      train_targets - target_mean)
            val_prediction = target_mean + val_kernel @ weights
            error = np.mean(np.abs(val_prediction - val_targets) / target_scale)
            if error < best_error:
                best_error = error
                best_model = dict(bandwidth=bandwidth, penalty=penalty, weights=weights,
                                  target_mean=target_mean, train_features=train_features)
    return best_model


def predict(features, model):
    distances = squared_distances(features, model["train_features"])
    kernel = np.exp(-distances / model["bandwidth"])
    return model["target_mean"] + kernel @ model["weights"]


def report_mae(label, predictions, targets):
    period, width, height = np.mean(np.abs(predictions - targets), axis=0)
    print(f"{label:20} P {period:7.2f} nm | w {width:7.2f} nm | h {height:7.2f} nm")


def train(args):
    data = training_data(args.root, args.polarization, angle=args.angle, limit=args.limit)
    # Keep whole geometries together, even when using every angle in the map.
    train_set, val_set, test_set = split(data, seed=args.seed)
    sets = (train_set, val_set, test_set)
    if any(len(part["X"]) == 0 for part in sets):
        raise ValueError("The dataset is too small for a train/validation/test split")
    if not np.isfinite(data["Y"]).all() or not np.isfinite(data["X"]).all():
        raise ValueError("Training data contains non-finite values")

    train_features, val_features, test_features = (
        part["Y"].reshape(len(part["X"]), -1) for part in sets
    )
    model = select_model(train_features, train_set["X"], val_features, val_set["X"])
    predictions = predict(test_features, model)
    nearest = squared_distances(test_features, train_features).argmin(axis=1)
    print("Train / validation / test geometries:", *(len(part["X"]) for part in sets))
    print(f"Selected regularization: {model['penalty']:g}")
    print("Held-out test MAE:")
    report_mae("Nearest spectrum", train_set["X"][nearest], test_set["X"])
    report_mae("Kernel ridge", predictions, test_set["X"])
    print("First held-out geometry index:", test_set["index"][0])

    args.model.parent.mkdir(parents=True, exist_ok=True)
    with args.model.open("wb") as output:
        np.savez_compressed(output, **model, material=data["material"],
                            polarization=args.polarization, wavelengths=data["wavelengths"],
                            angles=data["angles"], test_indices=test_set["index"])
    print(f"Saved {args.model}")


def predict_file(args):
    with np.load(args.model) as archive:
        model = dict(archive)
    wavelengths, angles = model["wavelengths"], model["angles"]
    if args.input.suffix.lower() == ".npz":
        with np.load(args.input) as sample:
            for key in ("material", "polarization", "wavelengths"):
                if not np.array_equal(sample[key], model[key]):
                    raise ValueError(f"Input {key} differs from the model metadata")
            sample_angles = sample["angles"]
            angle_indices = np.searchsorted(sample_angles, angles)
            if (np.any(angle_indices >= len(sample_angles))
                    or not np.array_equal(sample_angles[angle_indices], angles)):
                raise ValueError("Input does not contain the angles required by the model")
            order_index = sample["orders"].tolist().index(0)
            transmission = sample["T_orders"][:, angle_indices, order_index]
    else:
        transmission = np.load(args.input)

    if len(angles) == 1 and transmission.ndim == 1:
        transmission = transmission[:, None]
    if transmission.shape != (len(wavelengths), len(angles)):
        raise ValueError(f"Expected T0 shape {(len(wavelengths), len(angles))}, got {transmission.shape}")
    if not np.isfinite(transmission).all() or transmission.min() < -1e-6 or transmission.max() > 1.01:
        raise ValueError("T0 must contain finite linear power ratios in [0, 1], within simulation tolerance")

    period, width, height = predict(transmission.reshape(1, -1).astype(np.float32), model)[0]
    print(f"Predicted geometry: P={period:.2f} nm, w={width:.2f} nm, h={height:.2f} nm")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train_parser = commands.add_parser("train", help="Train and evaluate on a held-out geometry split")
    train_parser.add_argument("--root", type=Path, default=Path("Dataset"))
    train_parser.add_argument("--polarization", choices=("TE", "TM"), default="TE")
    train_parser.add_argument("--angle", type=float, help="Train on one angle instead of the full map")
    train_parser.add_argument("--seed", type=int, default=0)
    train_parser.add_argument("--limit", type=int, help="Use the first N simulations (default all available)")
    train_parser.add_argument("--model", type=Path, default=Path("runs/ridge/inverse_model.npz"))
    train_parser.set_defaults(run=train)

    predict_parser = commands.add_parser("predict", help="Predict geometry from a spectrum or map")
    predict_parser.add_argument("input", type=Path, help="Dataset .npz or a linear T0 .npy array")
    predict_parser.add_argument("--model", type=Path, default=Path("runs/ridge/inverse_model.npz"))
    predict_parser.set_defaults(run=predict_file)

    args = parser.parse_args()
    try:
        args.run(args)
    except (FileNotFoundError, KeyError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
