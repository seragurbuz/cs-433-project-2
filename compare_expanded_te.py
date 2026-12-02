"""Retrain TE models on an expanded dataset with the original holdout."""

import argparse
import json
from pathlib import Path

import numpy as np

import helpers
from analyze_errors import predict_checkpoint
from compare_models import fit_cnn, summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("artifacts/rectangular_ridges"))
    parser.add_argument("--reference", type=Path, default=Path("artifacts/te_validation"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/expanded_te"))
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--original-count", type=int, default=700)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--patience", type=int, default=8)
    args = parser.parse_args()
    if min(args.epochs, args.threads, args.batch_size, args.patience) < 1 or args.original_count < 10:
        parser.error("Expected positive training options and at least ten original geometries")

    import torch

    torch.set_num_threads(args.threads)
    reference = json.loads((args.reference / f"seed{args.seed}.json").read_text(encoding="utf-8"))
    data = helpers.training_data(args.root, "aSiH", "TE", verbose=False)
    targets, indices = data["X"], data["index"]
    original = np.flatnonzero(indices < args.original_count)
    np.testing.assert_array_equal(indices[original], np.arange(args.original_count))
    split_data = dict(X=targets[original], Y=original, index=indices[original])
    old_train, val, test = (part["Y"] for part in helpers.split(split_data, seed=args.seed))
    np.testing.assert_array_equal(indices[test], reference["test_indices"])
    np.testing.assert_array_equal(targets[test], reference["targets_nm"])

    holdout = {tuple(targets[i]) for i in np.concatenate((val, test))}
    added = [i for i in np.flatnonzero(indices >= args.original_count) if tuple(targets[i]) not in holdout]
    if not added:
        raise ValueError("No new training geometries found")
    train = np.concatenate((old_train, added))
    if any(tuple(targets[i]) in holdout for i in train):
        raise ValueError("Training contains a geometry reserved for validation or test")
    print(f"Train {len(old_train)} -> {len(train)} | fixed validation {len(val)} | fixed test {len(test)}", flush=True)

    args.output.mkdir(parents=True, exist_ok=True)
    report = dict(seed=args.seed, training_count_old=len(old_train), training_count_new=len(train),
                  epochs_limit=args.epochs, validation_indices=indices[val].tolist(), test_indices=indices[test].tolist(),
                  targets_nm=targets[test].tolist(), models={})

    def record(name, before, after):
        scores = {}
        for version, predicted in (("old", before), ("new", after)):
            errors = np.abs(predicted - targets[test])
            scores[version] = dict(summarize(predicted, targets[test], 25),
                                   height_p90_nm=float(np.percentile(errors[:, 2], 90)),
                                   joint_counts={t: int((errors <= t).all(axis=1).sum()) for t in (25, 50)},
                                   predictions_nm=predicted.tolist())
            print(f"{name} {version}: MAE {np.round(scores[version]['mae_nm'], 2)} nm, "
                  f"joint counts {scores[version]['joint_counts']}", flush=True)
        report["models"][name] = scores
        (args.output / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    rows = (train, val, test)
    old_t0 = np.array(reference["predictions_nm"]["T0"])
    t0 = data["Y"].transpose(0, 3, 1, 2)
    reference_path = args.reference / f"seed{args.seed}_T0.pt"
    np.testing.assert_allclose(predict_checkpoint(reference_path, t0[test], args.batch_size), old_t0, atol=0.05)
    new_t0 = fit_cnn(t0, targets, rows, args, args.output / "T0.pt")["cnn"]
    record("T0", old_t0, new_t0)

    reflection = helpers.training_data(args.root, "aSiH", "TE", quantity="R", verbose=False)
    for key in ("X", "index", "wavelengths", "angles"):
        np.testing.assert_array_equal(data[key], reflection[key])
    paired = np.concatenate((t0, reflection["Y"].transpose(0, 3, 1, 2)), axis=1)
    del data, reflection, t0
    old_paired = np.array(reference["predictions_nm"]["T0_R0"])
    reference_path = args.reference / f"seed{args.seed}_T0_R0.pt"
    np.testing.assert_allclose(predict_checkpoint(reference_path, paired[test], args.batch_size), old_paired, atol=0.05)
    new_paired = fit_cnn(paired, targets, rows, args, args.output / "T0_R0.pt")["cnn"]
    record("T0_R0", old_paired, new_paired)
    record("mean", (old_t0 + old_paired) / 2, (new_t0 + new_paired) / 2)


if __name__ == "__main__":
    main()
