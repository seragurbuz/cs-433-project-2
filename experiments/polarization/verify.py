"""Check geometry coverage and recompute joint success and error from saved predictions."""
import argparse
import csv

import numpy as np

from experiments.shared.cv_split import fold_ids
from experiments.shared.prepare import verify
from . import IDS, PACKAGE, RUN

CHANNELS = ("TE", "TM", "BOTH")
DIMS = ("period", "width", "height")


def scores(folder, filename, truth, targets, expected, direct=False):
    predictions = {channel: {} for channel in CHANNELS}
    with (folder / filename).open(newline="") as f:
        for row in csv.DictReader(f):
            if direct and row["experiment"] != "whole":
                continue
            gid = int(row["geometry_id"])
            channel = row["channel"]
            if gid not in targets or int(row.get("fold", 0)) != targets[gid]:
                raise ValueError(f"Wrong split or fold for {gid} in {filename}")
            if gid in predictions[channel]:
                raise ValueError(f"Repeated geometry {gid} for {channel} in {filename}")
            predictions[channel][gid] = [float(row[d]) for d in DIMS]
    for channel, count in zip(CHANNELS, expected, strict=True):
        group = predictions[channel]
        if set(group) != set(targets):
            raise ValueError(f"Incomplete coverage in {filename}")
        ids = sorted(group)
        errors = np.abs(np.array([group[i] for i in ids]) - truth[ids])
        if not np.isfinite(errors).all():
            raise ValueError(f"Nonfinite errors in {filename}")
        passed = int((errors.max(axis=1) <= 20).sum())
        print(f"{filename:26} {channel:4} {passed:4}/{len(ids)} ({100*passed/len(ids):5.2f}%) "
              f"MAE in nm {errors.mean(axis=0).round(2)}")
        if folder.name == "results" and passed != count:
            raise ValueError(f"Expected {count} passes, found {passed}")


def main(replay):
    with np.load(IDS, allow_pickle=False) as ids:
        truth = ids["geometry"]
        verify("geometry", truth)
        equal = dict.fromkeys(ids["test"], 0)
        if len(equal) != 400 or np.intersect1d(ids["test"], ids["train_large"]).size:
            raise ValueError("Invalid equal-budget holdout")
    whole = {gid: fold for fold, _, _, test in fold_ids(len(truth)) for gid in test}
    if len(whole) != len(truth):
        raise ValueError("Missing out-of-fold cases")
    folder = RUN if replay else PACKAGE / "results"
    scores(folder, "whole_forward.csv", truth, whole, (4025, 3696, 4636))
    scores(folder, "equal_readings.csv", truth, equal, (321, 312, 372))
    if not replay or (folder / "direct_polarizations.csv").exists():
        scores(folder, "direct_polarizations.csv", truth, whole, (134, 344, 637), direct=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true", help="Score newly computed forward predictions")
    main(parser.parse_args().replay)
