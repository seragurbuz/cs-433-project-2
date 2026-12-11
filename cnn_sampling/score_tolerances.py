"""Rescore the saved sampling-study test predictions at 5, 10 and 20 nm."""

import json

import numpy as np

from .placements.train import run_path as placement_path
from .score import DIMENSIONS, load_errors, verify_split
from .train import HERE, REPO, fold_ids, run_path
from expanded_study.prepare import verify


def reports():
    for seed, filename in ((71, "results.json"), (137, "confirmation.json")):
        for grid in json.loads((HERE / filename).read_text(encoding="utf-8"))["grids"]:
            nw, na = grid["wavelength_count"], grid["angle_count"]
            yield f"uniform_{nw}x{na}", seed, grid, grid["joint_pass"], False
    placement = json.loads((HERE / "placements/results.json").read_text(encoding="utf-8"))
    for layout in placement["layouts"]:
        for seed, scores in layout["seeds"].items():
            yield layout["name"], int(seed), layout, scores["joint_pass"], True


def main():
    with np.load(REPO / "expanded_study/data/ids.npz", allow_pickle=False) as data:
        truth = data["geometry"]
    verify("geometry", truth)
    splits = list(fold_ids(len(truth)))
    for _, train, val, test in splits:
        verify_split((train, val, test))
    np.testing.assert_array_equal(np.sort(np.concatenate([s[3] for s in splits])), np.arange(len(truth)))

    rows = []
    for name, seed, grid, reference_pass, placed in reports():
        nw, na = grid["wavelength_count"], grid["angle_count"]
        folds = []
        for fold, train, val, test in splits:
            path = placement_path(name, seed, fold) if placed else run_path(nw, na, fold, seed=seed)
            folds.append(load_errors(path, fold, (train, val, test), truth, nw, na, False, seed=seed))
        errors = np.concatenate(folds)
        worst = errors.max(axis=1)
        joint = {t: int(np.count_nonzero(worst <= t)) for t in (5, 10, 20)}
        if joint[20] != reference_pass:
            raise ValueError(f"20 nm count mismatch for {name}, seed {seed}")
        individual = {t: dict(zip(DIMENSIONS, (errors <= t).sum(axis=0).tolist())) for t in joint}
        required = int(np.ceil(.9 * len(worst)))
        rows.append(dict(layout=name, seed=seed, wavelength_count=nw, angle_count=na,
                         n=len(worst), joint_pass=joint, individual_pass=individual,
                         tolerance_for_90pct_nm=float(np.sort(worst)[required - 1])))

    report = {
        "criterion": "All three absolute errors on the same held-out grating must be <= the tolerance in nm.",
        "sampling": "Five disjoint geometry folds, clean simulated TE/TM, vanilla CNN. Each row scores one layout and seed.",
        "layouts": len({r["layout"] for r in rows}),
        "checked_layout_seed_pairs": len(rows),
        "runs": rows,
    }
    output = HERE / "tolerance_results.json"
    temporary = output.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(output)
    for seed in (71, 137):
        available = [r for r in rows if r["seed"] == seed]
        for t in (5, 10):
            best = max(available, key=lambda r: r["joint_pass"][t])
            print(seed, t, len(available), best["layout"], best["joint_pass"][t], best["n"])


if __name__ == "__main__":
    main()
