"""Recompute the three clean grid comparisons from matched per-grating predictions."""

import argparse
from pathlib import Path

import numpy as np

from ..verify import DEFAULT_RESULTS, METRICS, SEEDS, check_csv, per_grating

RESULTS = Path(__file__).resolve().parent / "results"
GRIDS = ("wide", "crop", "main")
PAIR_METRICS = ("b_minus_a", "ci_low", "ci_high")


def scores(archive):
    """Check the held-out geometries and rebuild all member and ensemble scores."""
    with np.load(DEFAULT_RESULTS / "held_out.npz", allow_pickle=False) as reference:
        np.testing.assert_array_equal(archive["ids"], reference["ids"])
        np.testing.assert_array_equal(archive["truth"], reference["truth"])
    np.testing.assert_array_equal(archive["ids"], np.random.default_rng(0).permutation(5000)[:500])
    np.testing.assert_array_equal(archive["seeds"], SEEDS)
    if set(archive.files) != {"ids", "truth", "seeds", *GRIDS}:
        raise ValueError("Expected one array of predictions for each of wide, crop and main")

    means, ensembles = {}, {}
    for grid in GRIDS:
        members = archive[grid]
        if members.shape != (len(SEEDS), 500, 3) or not np.isfinite(members).all():
            raise ValueError(f"Invalid predictions on {grid}")
        for seed, pred in zip(SEEDS, members, strict=True):
            means[grid, str(seed)] = per_grating(pred[None], archive["truth"]).mean(0)
        # The stored predictions were decoded to nm before averaging.
        ensembles[grid] = per_grating(members.mean(0, keepdims=True), archive["truth"])
        means[grid, "ensemble"] = ensembles[grid].mean(0)

    samples = np.random.default_rng(312).integers(500, size=(10000, 500))
    paired = {}
    for a, b in zip(GRIDS, GRIDS[1:]):
        change = ensembles[b] - ensembles[a]
        for index, metric in ((0, "mae_nm"), (-1, "joint_20_pp")):
            delta = change[:, index]
            lo, hi = np.quantile(delta[samples].mean(1), (0.025, 0.975))
            paired[a, b, metric] = (delta.mean(), lo, hi)
    return means, paired


def main(results=RESULTS):
    with np.load(results / "held_out.npz", allow_pickle=False) as archive:
        means, paired = scores(archive)
    check_csv(results / "metrics.csv", ("grid", "model"), METRICS, means)
    check_csv(results / "paired.csv", ("a", "b", "metric"), PAIR_METRICS, paired)
    print(f"Verified {len(means)} grid scores and {len(paired)} paired intervals on 500 test gratings.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS)
    main(parser.parse_args().results)
