"""Five-fold predictions from the paired 1%-noise direct CNN on clean gratings."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from experiments.sparse_cnn.baseline.common import load_data
from experiments.sparse_cnn.baseline.gaussian_resnet import fit_and_score
from experiments.shared.cv_split import fold_ids

RESULTS = Path(__file__).resolve().parent / "results"
FIELDS = ("fold", "geometry_id", "period", "width", "height")


def check_file(path, fold, test):
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError(f"Unexpected prediction columns in {path}")
        rows = list(reader)
    np.testing.assert_array_equal([int(r["geometry_id"]) for r in rows], test)
    if any(int(r["fold"]) != fold for r in rows):
        raise ValueError(f"Incorrect fold in {path}")
    predictions = np.array([[float(r[key]) for key in FIELDS[2:]] for r in rows])
    if predictions.shape != (len(test), 3) or not np.isfinite(predictions).all():
        raise ValueError(f"Invalid predictions in {path}")


def run_fold(fold):
    geometry, features, _ = load_data()
    _, train, val, test = next(s for s in fold_ids(len(geometry)) if s[0] == fold)
    if (len(train), len(val), len(test)) != (3900, 100, 1000):
        raise ValueError("Unexpected fold sizes")
    np.testing.assert_array_equal(np.sort(np.r_[train, val, test]), np.arange(len(geometry)))
    RESULTS.mkdir(exist_ok=True, parents=True)
    path = RESULTS / f"cnn_fold{fold}.csv"
    if not path.exists():
        torch.set_num_threads(2)
        raw = features["BOTH"]
        with threadpool_limits(limits=1, user_api="blas"):
            pred = fit_and_score("gauss010", train, test, raw, geometry, {"clean": raw[test]})["clean"]
        tmp = path.with_suffix(".tmp")
        with tmp.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(FIELDS)
            writer.writerows((fold, gid, *row) for gid, row in zip(test, pred, strict=True))
        check_file(tmp, fold, test)
        tmp.replace(path)
    check_file(path, fold, test)
    print(f"Verified 1,000 held-out predictions for CNN fold {fold}", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--folds", type=int, nargs="+", choices=range(1, 6), default=list(range(1, 6)))
    cli.add_argument("--workers", type=int, choices=(1, 2), default=1)
    args = cli.parse_args()
    folds = list(dict.fromkeys(args.folds))
    if args.workers == 1:
        for k in folds:
            run_fold(k)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(run_fold, folds))
