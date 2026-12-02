"""Compare TE, TM, and paired TE/TM transmission on the expanded holdout."""

import argparse
import json
from pathlib import Path

import numpy as np

import helpers
from analyze_errors import predict_checkpoint
from compare_models import fit_cnn, summarize


def fixed_split(targets, indices, reference):
    by_index = {index: row for row, index in enumerate(indices)}
    val, test = (np.array([by_index[i] for i in reference[f"{name}_indices"]]) for name in ("validation", "test"))
    np.testing.assert_array_equal(targets[test], reference["targets_nm"])
    held_out = {tuple(targets[i]) for i in np.concatenate((val, test))}
    original_count = reference["training_count_old"] + len(val) + len(test)
    original = np.flatnonzero(indices < original_count)
    np.testing.assert_array_equal(indices[original], np.arange(original_count))
    original_data = dict(X=targets[original], Y=original, index=indices[original])
    old_train, old_val, old_test = (part["Y"] for part in helpers.split(original_data, seed=reference["seed"]))
    np.testing.assert_array_equal(old_val, val)
    np.testing.assert_array_equal(old_test, test)
    added = [i for i in np.flatnonzero(indices >= original_count) if tuple(targets[i]) not in held_out]
    train = np.concatenate((old_train, added))
    if len(train) != reference["training_count_new"]:
        raise ValueError("The reconstructed training set size differs from the expanded TE run")
    return train, val, test


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("artifacts/rectangular_ridges"))
    parser.add_argument("--reference", type=Path, default=Path("artifacts/expanded_te"))
    parser.add_argument("--output", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--four-channel-only", action="store_true",
                      help="Add TE/TM transmission and reflection to the saved transmission comparison")
    mode.add_argument("--fresh-split", action="store_true",
                      help="Train the four-channel model on a new 80/10/10 geometry split")
    args = parser.parse_args()
    if args.output is None:
        args.output = Path("artifacts/expanded_polarizations_fresh" if args.fresh_split
                           else "artifacts/expanded_polarizations")
    reference = json.loads((args.reference / "results.json").read_text(encoding="utf-8"))
    args.seed, args.epochs = reference["seed"], reference["epochs_limit"]
    args.threads, args.batch_size, args.patience = 8, 16, 8

    import torch

    torch.set_num_threads(args.threads)
    te = helpers.training_data(args.root, "aSiH", "TE", verbose=False)
    tm = helpers.training_data(args.root, "aSiH", "TM", verbose=False)
    for key in ("index", "X", "wavelengths", "angles"):
        np.testing.assert_array_equal(te[key], tm[key], err_msg=f"TE and TM differ in {key}")
    targets, indices = te["X"], te["index"]
    if args.fresh_split:
        if len({tuple(target) for target in targets}) != len(targets):
            raise ValueError("Fresh geometry split requires unique (P, w, h) rows")
        split_data = dict(X=targets, Y=np.arange(len(indices)), index=indices)
        rows = tuple(part["Y"] for part in helpers.split(split_data, seed=args.seed))
    else:
        rows = fixed_split(targets, indices, reference)
    train, val, test = rows
    print(f"Geometry split: {len(train)} train, {len(val)} validation, {len(test)} test", flush=True)

    te_maps, tm_maps = (data["Y"].transpose(0, 3, 1, 2) for data in (te, tm))
    del te, tm
    if not args.fresh_split:
        prediction = np.array(reference["models"]["T0"]["new"]["predictions_nm"])
        np.testing.assert_allclose(predict_checkpoint(args.reference / "T0.pt", te_maps[test], args.batch_size),
                                   prediction, atol=0.05)
    args.output.mkdir(parents=True, exist_ok=True)
    report = dict(seed=args.seed, training_count=len(train), epochs_limit=args.epochs,
                  validation_indices=indices[val].tolist(), test_indices=indices[test].tolist(),
                  targets_nm=targets[test].tolist(), models={})
    results_path = args.output / "results.json"
    if args.four_channel_only:
        previous = json.loads(results_path.read_text(encoding="utf-8"))
        if any(previous[key] != value for key, value in report.items() if key != "models"):
            raise ValueError("Saved polarization results use a different split or training budget")
        report["models"] = previous["models"]

    def record(name, predictions):
        actual = targets[test]
        errors = np.abs(predictions - actual)
        scores = dict(summarize(predictions, actual, 25),
                      height_p90_nm=float(np.percentile(errors[:, 2], 90)),
                      joint_counts={t: int((errors <= t).all(axis=1).sum()) for t in (25, 50)},
                      predictions_nm=predictions.tolist())
        report["models"][name] = scores
        results_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"{name}: MAE {np.round(scores['mae_nm'], 2)} nm, joint counts {scores['joint_counts']}", flush=True)

    if args.four_channel_only or args.fresh_split:
        channels = np.empty((len(indices), 4, *te_maps.shape[2:]), dtype=np.float32)
        channels[:, 0], channels[:, 2] = te_maps[:, 0], tm_maps[:, 0]
        del te_maps, tm_maps
        for channel, pol in ((1, "TE"), (3, "TM")):
            reflected = helpers.training_data(args.root, "aSiH", pol, quantity="R", verbose=False)
            np.testing.assert_array_equal(reflected["index"], indices)
            np.testing.assert_array_equal(reflected["X"], targets)
            channels[:, channel] = reflected["Y"][..., 0]
            del reflected
        print("Training TE/TM transmission + reflection", flush=True)
        result = fit_cnn(channels, targets, rows, args, args.output / "TE_TM_T0_R0.pt")
        record("TE_TM_T0_R0", result["cnn"])
        return

    record("TE", prediction)
    print("Training TM", flush=True)
    tm_pred = fit_cnn(tm_maps, targets, rows, args, args.output / "TM.pt")["cnn"]
    record("TM", tm_pred)
    record("TE_TM_prediction_average", (prediction + tm_pred) / 2)
    paired = np.concatenate((te_maps, tm_maps), axis=1)
    del te_maps, tm_maps
    print("Training paired TE + TM", flush=True)
    record("TE_TM_paired", fit_cnn(paired, targets, rows, args, args.output / "TE_TM.pt")["cnn"])


if __name__ == "__main__":
    main()
