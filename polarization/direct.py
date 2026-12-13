"""Run the original 32-unit scan-to-geometry MLP on TE, TM, or both coarse maps."""
import csv

import numpy as np
from threadpoolctl import threadpool_limits

import copy
from pathlib import Path
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from .cv_split import fold_ids

ROOT = Path(__file__).resolve().parent
DIMS = ["period", "width", "height"]


def fit_model(train, validation, seed=42):
    inputs = StandardScaler().fit(train["Y"])
    targets = StandardScaler().fit(train["X"])
    x_train = inputs.transform(train["Y"])
    y_train = targets.transform(train["X"]).astype(np.float32)
    x_val = inputs.transform(validation["Y"])
    y_val = targets.transform(validation["X"])
    mlp = MLPRegressor(
        hidden_layer_sizes=(32,), activation="relu", solver="adam",
        learning_rate_init=0.001, batch_size=32, alpha=0.0001,
        random_state=np.random.RandomState(seed),
    )

    best_loss, best_epoch, best_model = np.inf, 0, None
    for epoch in range(1, 401):
        mlp.partial_fit(x_train, y_train)
        loss = np.mean((mlp.predict(x_val) - y_val) ** 2)
        if loss < best_loss:
            best_loss = float(loss)
            best_epoch = epoch
            best_model = copy.deepcopy(mlp)
        if epoch - best_epoch >= 40:
            break
    if best_model is None:
        raise ValueError("Training produced no finite validation score.")
    model = {
        "mlp": best_model, "inputs": inputs, "targets": targets,
        "wavelengths": train["wavelengths"], "angles": train["angles"],
    }
    return model, best_epoch, epoch, best_loss


def predict(model, optical_features):
    scaled = model["inputs"].transform(optical_features)
    return model["targets"].inverse_transform(model["mlp"].predict(scaled))


def fit_predict(features, geometry, train, val, test):
    # fit_model uses the axes only as checkpoint metadata. Models here are scored in memory.
    training = dict(X=geometry[train], Y=features[train], wavelengths=None, angles=None)
    validation = dict(X=geometry[val], Y=features[val])
    model, epoch, epochs_run, loss = fit_model(training, validation)
    return predict(model, features[test]), dict(
        best_epoch=epoch, epochs_run=epochs_run, best_validation_scaled_mse=loss
    )


def main():
    with np.load(ROOT / "data/arrays.npz", allow_pickle=False) as data:
        geometry = data["geometry"]
        features = {p: np.ascontiguousarray(data["sparse_" + p].reshape(len(geometry), 549),
                                             dtype=np.float32) for p in ("TE", "TM")}
        old_train, old_val, old_test = (data[k] for k in ("train_old", "val", "legacy_test"))
    features["BOTH"] = np.concatenate([features["TE"], features["TM"]], axis=1)
    destination = ROOT / "replay"
    destination.mkdir(exist_ok=True)
    output = destination / "direct_polarizations.csv"
    temp = output.with_suffix(".tmp")
    experiments = {
        "original": [(0, old_train, old_val, old_test)],
        "whole": list(fold_ids(len(geometry))),
    }
    with temp.open("w", newline="", encoding="utf-8") as stream, threadpool_limits(1, user_api="blas"):
        writer = csv.writer(stream)
        writer.writerow(["experiment", "fold", "channel", "geometry_id", *DIMS])
        for experiment, splits in experiments.items():
            for channel, x in features.items():
                estimates, ids = [], []
                for fold, train, val, test in splits:
                    partitions = np.concatenate([train, val, test])
                    if len(np.unique(partitions)) != len(partitions):
                        raise ValueError("Geometry overlap within fold")
                    pred, _ = fit_predict(x, geometry, train, val, test)
                    if pred.shape != (len(test), 3) or not np.isfinite(pred).all():
                        raise ValueError("Missing or nonfinite estimates")
                    writer.writerows((experiment, fold, channel, i, *row)
                                     for i, row in zip(test, pred, strict=True))
                    estimates.append(pred)
                    ids.append(test)
                ids = np.concatenate(ids)
                expected = old_test if experiment == "original" else np.arange(len(geometry))
                np.testing.assert_array_equal(np.sort(ids), np.sort(expected))
                error = np.abs(np.concatenate(estimates).astype(float) - geometry[ids])
                print(experiment, channel, len(ids), (error <= 20).all(axis=1).sum(), flush=True)
    temp.replace(output)


if __name__ == "__main__":
    main()
