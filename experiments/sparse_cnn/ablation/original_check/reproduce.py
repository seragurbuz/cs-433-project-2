"""Reproduce the archived five-fold CNN using the unchanged CPU training routine."""
import csv
import os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "2"

import numpy as np
from experiments.sparse_cnn.baseline import cnn
from experiments.shared.cv_split import fold_ids
from experiments.sparse_cnn.baseline.common import load_data

HERE = Path(__file__).resolve().parent
ARCHIVE = Path(cnn.__file__).resolve().parent / "results"


def run(fold):
    # The original entry point reuses existing files. Use an isolated new destination.
    cnn.RESULTS = HERE
    cnn.run_fold(fold)


def summarize():
    truth, _, _ = load_data()
    rows = []
    estimates, original, actual = [], [], []
    for fold, train, val, test in fold_ids(len(truth)):
        files = [d / f"cnn_fold{fold}.csv" for d in (HERE, ARCHIVE)]
        for file in files:
            cnn.check_file(file, fold, test)
        pred, ref = (np.loadtxt(file, delimiter=",", skiprows=1, usecols=(2,3,4)) for file in files)
        estimates.append(pred)
        original.append(ref)
        actual.append(truth[test])
        rows.append(score(fold, pred, ref, truth[test]))
    rows.append(score("all",np.vstack(estimates),np.vstack(original),np.vstack(actual)))
    with (HERE / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row, flush=True)


def score(fold, pred, ref, y):
    error = np.abs(pred-y)
    baseline = np.abs(ref-y)
    passes = error.max(axis=1) <= 20
    archived = baseline.max(axis=1) <= 20
    return dict(fold=fold, n=len(y), pass20=int(passes.sum()), pct20=100*passes.mean(),
                archive_pass20=int(archived.sum()), flips=int((passes!=archived).sum()),
                max_difference_nm=np.abs(pred-ref).max(), mae_nm=error.mean(),
                archive_mae_nm=baseline.mean())


if __name__=="__main__":
    # One process here and one spawned worker; each uses two Torch CPU threads.
    with ProcessPoolExecutor(max_workers=1) as pool:
        other = [pool.submit(run, f) for f in (2,4)]
        for fold in (1,3,5):
            run(fold)
        for future in other:
            future.result()
    summarize()
