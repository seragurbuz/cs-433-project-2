"""Compare the target-specific fits with paired vanilla CNN predictions on the same gratings."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from experiments.resolution.placements.score import check_layout, check_normalization, references
from experiments.resolution.placements.train import run_path as placement_path
from experiments.resolution.score import DIMENSIONS, load_errors
from experiments.resolution.train import SETTINGS, run_path as uniform_path
from .train import load_protocol, run_path


HERE = Path(__file__).resolve().parent
CUTOFFS = (5, 10, 20)


def predictions(path, truth, fold, ids):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    np.testing.assert_array_equal([int(row["geometry_id"]) for row in rows], ids)
    np.testing.assert_array_equal([int(row["fold"]) for row in rows], np.full(len(ids), fold))
    pred = np.array([[float(row[key]) for key in DIMENSIONS] for row in rows])
    if not np.isfinite(pred).all():
        raise ValueError(f"Nonfinite predictions in {path}")
    return np.abs(pred - truth[ids])


def targeted_errors(path, protocol, layout, seed, target, split, truth, stats):
    fold, train, val, test = split
    if json.loads((path / "layout.json").read_text(encoding="utf-8")) != layout:
        raise ValueError(f"Unexpected layout at {path}")
    waves, angles = check_layout(layout, baseline=True)
    check_normalization(path, stats, waves, angles, seed)
    state = torch.load(path / "best.pt", map_location="cpu", weights_only=True)
    settings = dict(vars(SETTINGS), seed=seed, target_tolerance_nm=target, joint_weight=protocol["joint_weight"])
    for key, expected in settings.items():
        if state["settings"][key] != expected:
            raise ValueError(f"Unexpected {key} at {path}")
    if state["channels"] != [2 * len(angles)]:
        raise ValueError(f"Unexpected angle or polarization count at {path}")
    for key, ids in (("train_ids", train), ("val_ids", val), ("test_ids", test)):
        np.testing.assert_array_equal(state[key].numpy(), ids)
    with (path / "history.csv").open(newline="") as stream:
        history = list(csv.DictReader(stream))
    np.testing.assert_array_equal([int(r["epoch"]) for r in history], np.arange(10, protocol["epochs"] + 1, 10))
    if not np.isfinite([float(r["val_mae"]) for r in history]).all():
        raise ValueError(f"Nonfinite validation history at {path}")
    best = min(history, key=lambda row: (-int(row[f"pass{target}"]), float(row["val_mae"])))
    if state["epoch"] != int(best["epoch"]) or state["val_mae"] != float(best["val_mae"]):
        raise ValueError(f"Wrong validation checkpoint at {path}")
    validation = predictions(path / "val.csv", truth, fold, val)
    np.testing.assert_allclose(validation.mean(), state["val_mae"], atol=1e-4, rtol=1e-5)
    # CSV output can round a coordinate by a fraction of one thousandth of a nm.
    max_error = validation.max(axis=1)
    exact_count = int(best[f"pass{target}"])
    if not np.count_nonzero(max_error < target - 1e-4) <= exact_count <= np.count_nonzero(max_error <= target + 1e-4):
        raise ValueError(f"Saved validation predictions disagree with checkpoint history at {path}")
    return predictions(path / "test.csv", truth, fold, test), state["epoch"]


def compare(baseline, targeted):
    old, new = baseline.max(axis=1), targeted.max(axis=1)
    scores = {}
    for t in CUTOFFS:
        a, b = old <= t, new <= t
        gained, lost = int((~a & b).sum()), int((a & ~b).sum())
        scores[t] = dict(vanilla_pass=int(a.sum()), targeted_pass=int(b.sum()),
                         gained=gained, lost=lost, change_pp=100 * (gained - lost) / len(b))
    return scores


def run(partial=False):
    plan = load_protocol()
    earlier = json.loads((HERE.parent / "tolerance_results.json").read_text(encoding="utf-8"))
    prior_counts = {(r["layout"], r["seed"]): r["joint_pass"] for r in earlier["runs"]}
    truth, splits, stats = references()
    if plan["folds"] != [s[0] for s in splits] or plan["seeds"] != [71, 137] or plan["tolerances_nm"] != [5, 10]:
        raise ValueError("Unexpected protocol folds, seeds or targets")
    runs, overlaps = [], []
    for layout in plan["layouts"]:
        name = layout["name"]
        waves, angles = check_layout(layout, baseline=True)
        nw, na = len(waves), len(angles)
        matched_ids = {}
        for seed in plan["seeds"]:
            vanilla = np.empty((len(truth), 3))
            for fold, train, val, test in splits:
                base_path = (uniform_path(nw, na, fold, seed=seed) if name.startswith("uniform_")
                             else placement_path(name, seed, fold))
                check_normalization(base_path, stats[fold], waves, angles, seed)
                vanilla[test] = load_errors(base_path, fold, (train, val, test), truth, nw, na, False, seed=seed)
            base_worst = vanilla.max(axis=1)
            for t in CUTOFFS:
                if int((base_worst <= t).sum()) != prior_counts[name, seed][str(t)]:
                    raise ValueError(f"Archived baseline mismatch for {name}, seed {seed}, {t} nm")
            for target in plan["tolerances_nm"]:
                if partial and not all((run_path(name, target, seed, s[0]) / "layout.json").is_file() for s in splits):
                    continue
                targeted = np.empty_like(vanilla)
                folds = []
                for split in splits:
                    fold, _, _, test = split
                    errors, epoch = targeted_errors(run_path(name, target, seed, fold), plan, layout, seed, target,
                                                    split, truth, stats[fold])
                    targeted[test] = errors
                    folds.append(dict(fold=fold, checkpoint_epoch=epoch, n=len(test), scores=compare(vanilla[test], errors)))
                scores = compare(vanilla, targeted)
                worst = targeted.max(axis=1)
                matched_ids[seed, target] = worst <= target
                runs.append(dict(layout=name, readings=2*nw*na, train_target_nm=target, seed=seed,
                                 n=len(truth), scores=scores, folds=folds, vanilla_mae_nm=float(vanilla.mean()),
                                 targeted_mae_nm=float(targeted.mean()),
                                 targeted_dimension_mae_nm=dict(zip(DIMENSIONS, targeted.mean(axis=0).tolist())),
                                 tolerance_for_90pct_nm=float(np.sort(worst)[int(np.ceil(.90 * len(worst))) - 1])))
                point = scores[target]
                print(f"{name}   {target} nm   seed {seed}   {point['vanilla_pass']} -> {point['targeted_pass']}/{len(truth)}"
                      f"   ({point['change_pp']:+.2f} pp)", flush=True)
        for target in plan["tolerances_nm"]:
            if all((s, target) in matched_ids for s in plan["seeds"]):
                both = np.logical_and.reduce([matched_ids[s, target] for s in plan["seeds"]])
                overlaps.append(dict(layout=name, train_target_nm=target, same_gratings_passing_both_seeds=int(both.sum())))
    if not partial:
        out = dict(criterion="All three absolute errors on the same held-out grating are at or below the cutoff in nm.",
                   design="Five disjoint test folds on 5000 simulated gratings. Each seed trained independently. "
                          "Within each layout and seed, gains and losses pair the same geometry IDs.",
                   runs=runs, seed_overlap_at_training_target=overlaps)
        dest = HERE / "results.json"
        temp = dest.with_suffix(".json.tmp")
        temp.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temp.replace(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true", help="Print results for completed five-fold runs only.")
    run(parser.parse_args().partial)
