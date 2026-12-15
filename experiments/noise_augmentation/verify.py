"""Verify archived predictions and scores, optionally checking regenerated checkpoints."""
import argparse

import numpy as np
import pandas as pd
import torch

from experiments.sparse_cnn.train import DATA
from experiments.shared.cv_split import fold_ids
from experiments.shared.prepare import verify
from .test_scans import OUT, STATIC, NOISY, get_models, metric
from .train_grid import GRIDS


def main(check_checkpoints=False):
    torch.set_num_threads(1)
    with np.load(DATA / "ids.npz", allow_pickle=False) as bundle:
        truth = bundle["geometry"]
    verify("geometry", truth)
    folds = list(fold_ids(len(truth)))
    np.testing.assert_array_equal(
        np.sort(np.concatenate([test for _, _, _, test in folds])), np.arange(len(truth))
    )
    summary = pd.read_csv(OUT / "summary.csv").set_index(["model", "case"])
    results = pd.read_csv(OUT / "folds.csv").set_index(["model", "case", "fold"])
    if not summary.index.is_unique or not results.index.is_unique:
        raise ValueError("Duplicate rows in the archived scores")
    methods = ["default", "ensemble", "none", "gauss2", "fresnel", "mixed"]
    reduced = [name for name in GRIDS if name != "full"]
    full_cases = set(STATIC + NOISY)
    reduced_cases = {"clean", "gauss1", "gauss2", "face2_gauss1_corrected"}
    count = checkpoints = 0
    for label in methods + reduced:
        if check_checkpoints and label != "default":  # Ensemble includes the default.
            for fold, train, val, test in folds:
                checkpoints += len(get_models(label, fold, train, val, test, "cpu"))
        with np.load(OUT / f"{label}.npz", allow_pickle=False) as saved:
            cases = reduced_cases if label in reduced else full_cases
            if set(saved.files) != cases:
                raise ValueError(f"Unexpected set of perturbations for {label}")
            for case in saved.files:
                pred = saved[case]
                repeats = 1 if case in STATIC else 3
                if pred.shape != (repeats, len(truth), 3) or not np.isfinite(pred).all():
                    raise ValueError(f"Invalid predictions in {label}/{case}")
                values = metric(label, case, pred, truth)
                row = summary.loc[(label, case)]
                np.testing.assert_allclose(
                    row.to_numpy(float), [values[key] for key in row.index],
                    rtol=1e-5, atol=1e-6, err_msg=f"{label}/{case}",
                )
                errors = np.abs(pred - truth)
                for fold, _, _, test in folds:
                    split_errors = errors[:, test]
                    rate = 100 * (split_errors.max(axis=2) <= 20).mean()
                    row = results.loc[(label, case, fold)]
                    np.testing.assert_allclose([row.pass20, row.mae], [rate, split_errors.mean()],
                                               rtol=1e-5, atol=1e-6)
                count += 1
    if len(summary) != count or len(results) != count * len(folds):
        raise ValueError("Unexpected extra rows in the archived scores")
    print(f"Verified {count} model/condition pairs on {len(truth):,} gratings.")
    if check_checkpoints:
        print(f"Verified the splits of {checkpoints} checkpoints.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", action="store_true",
                        help="Also check the 60 fold checkpoints after retraining.")
    main(parser.parse_args().checkpoints)
