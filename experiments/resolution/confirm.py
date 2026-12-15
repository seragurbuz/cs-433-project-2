"""Recheck specified grids with a second initialization on the same five outer folds."""

import argparse
import json

import numpy as np
import torch

from .score import score_grid, verify_split
from .train import HERE, base, fold_ids, parse_grid, train_grid


SEED = 137
PLAN = HERE / "confirmation_plan.json"
RESULTS = HERE / "confirmation.json"


def lock_plan(grids):
    """Record the complete list before fitting or reading any seed-137 predictions."""
    plan = {
        "selection_seed": 71,
        "confirmation_seed": SEED,
        "grids": [list(grid) for grid in grids],
        "margin_control": "Includes the cheapest primary grid with at least 91% pooled and at least 90% in every fold, if one exists.",
        "interpretation": "Repeat training on the same held-out geometries with a different initialization.",
    }
    if PLAN.exists():
        if json.loads(PLAN.read_text(encoding="utf-8")) != plan:
            raise ValueError(f"Requested confirmation grids differ from the previously recorded list in {PLAN}")
    else:
        with PLAN.open("x", encoding="utf-8") as stream:
            json.dump(plan, stream, indent=2)
            stream.write("\n")
    return plan


def select_grids(requested):
    # Include a control selected for a margin above the cutoff on the primary
    # seed. Pick every tie before reading or training any second-seed model.
    primary = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
    margin = [g for g in primary["grids"] if g["joint_rate"] >= 0.91 and g["minimum_fold_rate"] >= 0.90]
    grids = set(requested)
    if margin:
        budget = min(g["readings"] for g in margin)
        grids.update((g["wavelength_count"], g["angle_count"]) for g in margin if g["readings"] == budget)
    return sorted(grids, key=lambda g: (g[0] * g[1], g[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--grids", nargs="+", type=parse_grid)
    mode.add_argument("--fixed-plan", action="store_true", help="Use the published confirmation plan")
    args = parser.parse_args()
    if args.fixed_plan:
        plan = json.loads(PLAN.read_text(encoding="utf-8"))
        if plan["confirmation_seed"] != SEED:
            raise ValueError("Confirmation plan uses a different seed")
        grids = plan["grids"]
    else:
        grids = select_grids(args.grids)
        plan = lock_plan(grids)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.allow_tf32 = True
    (full,), y = base.load("sparse")
    truth = y.cpu().numpy().astype(np.float64)
    splits = list(fold_ids(len(truth)))
    for _, train, val, test in splits:
        verify_split((train, val, test))
    np.testing.assert_array_equal(np.sort(np.concatenate([s[3] for s in splits])), np.arange(len(truth)))
    for wavelengths, angles in grids:
        train_grid(full, y, wavelengths, angles, splits, seed=SEED)
    scores = [
        score_grid(wavelengths, angles, truth, splits, partial=False, seed=SEED)
        for wavelengths, angles in grids
    ]
    staged = RESULTS.with_suffix(".json.tmp")
    staged.write_text(
        json.dumps({"plan": plan, "grids": scores}, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    staged.replace(RESULTS)
    for grid in scores:
        print(
            f"{grid['wavelength_count']}x{grid['angle_count']}, seed {SEED}, "
            f"{grid['joint_pass']}/{grid['n']} ({grid['joint_rate']:.2%})"
        )


if __name__ == "__main__":
    main()
