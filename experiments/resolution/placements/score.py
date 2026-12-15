"""Audit saved placement predictions and count joint 20 nm passes per training seed."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiments.resolution.score import TARGET, TOLERANCE, load_errors, measure, verify_split
from experiments.resolution.train import REPO, SETTINGS, fold_ids, indices, run_path
from experiments.shared.prepare import verify


HERE = Path(__file__).resolve().parent
SEEDS = (71, 137)


def references():
    data = REPO / "shared/data"
    with np.load(data / "ids.npz", allow_pickle=False) as source:
        truth = source["geometry"]
    verify("geometry", truth)
    pols = []
    for pol in ("TE", "TM"):
        native = np.load(data / "staging" / f"sparse_{pol}.npy", allow_pickle=False)
        verify(pol, native)
        pols.append(native.reshape(-1, 61, 9))
    # Accumulate each native pixel in double precision, independently of training.
    features = np.stack(pols, axis=-1)
    splits = list(fold_ids(len(truth)))
    np.testing.assert_array_equal(np.sort(np.concatenate([s[3] for s in splits])), np.arange(len(truth)))
    stats = {}
    for fold, train, val, test in splits:
        verify_split((train, val, test))
        x = features[train]
        stats[fold] = (x.mean(axis=0, dtype=np.float64),
                       x.std(axis=0, dtype=np.float64, ddof=1).clip(min=.025))
    return truth, splits, stats


def check_layout(layout, *, baseline=False):
    waves, angles = (np.asarray(layout[k]) for k in ("wavelength_indices", "angle_indices"))
    for axis, max_index, min_points in ((waves, 60, 2), (angles, 8, 1)):
        if (axis.ndim != 1 or len(axis) < min_points or axis.dtype.kind not in "iu" or
                np.any(np.diff(axis) <= 0) or axis.min() < 0 or axis.max() > max_index):
            raise ValueError(f"Invalid native index selection in {layout['name']}")
    np.testing.assert_array_equal(500 + 20 * waves, layout["wavelength_nm"])
    np.testing.assert_array_equal(10 * angles, layout["angle_deg"])
    if not baseline and (len(waves) > 31 or len(angles) > 6):
        raise ValueError(f"Layout exceeds requested sampling bounds in {layout['name']}")
    return waves, angles


def check_normalization(path, stats, waves, angles, seed):
    state = torch.load(path / "best.pt", weights_only=True, map_location="cpu")
    for k, v in (vars(SETTINGS) | {"seed": seed}).items():
        if state["settings"][k] != v:
            raise ValueError(f"Unexpected {k} in {path}")
    for key, full in zip(("centers", "scales"), stats, strict=True):
        reference = full[np.ix_(waves, angles)].reshape(len(waves), 2 * len(angles))
        np.testing.assert_allclose(state[key][0].numpy(), reference, rtol=5e-6, atol=1e-6,
                                   err_msg=f"{path}: {key} do not match training maps and coordinates")


def count_layout(layout, truth, splits, stats, *, baseline=False, partial=False):
    waves, angles = check_layout(layout, baseline=baseline)
    label = layout["name"]
    nw, na = len(waves), len(angles)
    report = dict(name=label, wavelength_nm=layout["wavelength_nm"], angle_deg=layout["angle_deg"],
                  wavelength_count=nw, angle_count=na, readings=2 * nw * na, seeds={})
    passes = {}
    for seed in SEEDS:
        errors = np.full((len(truth), 3), np.nan)
        folds = {}
        for fold, train, val, test in splits:
            path = (run_path(nw, na, fold, seed=seed) if baseline else
                    HERE / "runs" / label / f"sparse_{seed}" / f"fold{fold}")
            if partial and not path.is_dir():
                continue
            if not baseline and json.loads((path / "layout.json").read_text(encoding="utf-8")) != layout:
                raise ValueError(f"Incorrect layout metadata in {path}")
            fold_errors = load_errors(path, fold, (train, val, test), truth, nw, na, False, seed=seed)
            check_normalization(path, stats[fold], waves, angles, seed)
            errors[test] = fold_errors
            folds[str(fold)] = measure(fold_errors)
        if len(folds) == len(splits):
            if not np.isfinite(errors).all():
                raise ValueError(f"Missing scores in {label}, seed {seed}")
            passes[seed] = np.all(errors <= TOLERANCE, axis=1)
            summary = measure(errors)
            summary["margin_over_required_gratings"] = summary["joint_pass"] - int(np.ceil(TARGET * len(truth)))
            summary["folds"] = folds
            report["seeds"][str(seed)] = summary
    report["complete"] = len(passes) == len(SEEDS)
    if report["complete"]:
        report["passes_both_seed_rates"] = all(s["joint_rate"] >= TARGET for s in report["seeds"].values())
        first, second = (passes[seed] for seed in SEEDS)
        report["geometries_passing_both_seeds"] = int(np.sum(first & second))
        report["fraction_passing_both_seeds"] = float(np.mean(first & second))
        report["geometries_passing_only_seed_71"] = int(np.sum(first & ~second))
        report["geometries_passing_only_seed_137"] = int(np.sum(second & ~first))
    return report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--partial", action="store_true", help="Show finished seeds without writing results.")
    args = cli.parse_args()
    phases = {}
    layouts = []
    phase_by_name = {}
    for phase, filename in (("initial", "manifest.json"), ("followup", "followup_manifest.json")):
        manifest = json.loads((HERE / filename).read_text(encoding="utf-8"))
        if tuple(manifest["seeds"]) != SEEDS or manifest["folds"] != [1, 2, 3, 4, 5] or not manifest["layouts"]:
            raise ValueError(f"Expected both original seeds and five folds in {filename}")
        phases[phase] = dict(manifest=filename, description=manifest["description"], layout_count=len(manifest["layouts"]))
        for layout in manifest["layouts"]:
            if layout["name"] in phase_by_name:
                raise ValueError(f"Duplicate layout name {layout['name']}")
            layouts.append(layout)
            phase_by_name[layout["name"]] = phase
    placements = {(tuple(l["wavelength_indices"]), tuple(l["angle_indices"])) for l in layouts}
    if len(placements) != len(layouts):
        raise ValueError("Duplicate wavelength and angle choices in manifest")
    truth, splits, stats = references()
    controls = {}
    for na in (6, 7):
        wave, angle = indices(31, 61), indices(na, 9)
        name = f"uniform_31x{na}"
        prior = dict(name=name, wavelength_nm=(500 + 20 * wave).tolist(), angle_deg=(10 * angle).tolist(),
                     wavelength_indices=wave.tolist(), angle_indices=angle.tolist())
        controls[f"prior_{name}"] = count_layout(prior, truth, splits, stats, baseline=True)
    rows = [count_layout(l, truth, splits, stats, partial=args.partial) | {"phase": phase_by_name[l["name"]]}
            for l in layouts]
    for row in [*controls.values(), *rows]:
        print(f"{row['name']:28} {row['readings']:3} readings  " + "   ".join(
            f"s{k}: {v['joint_pass']}/{v['n']} ({v['joint_rate']:.2%})" for k,v in row["seeds"].items()))
    if args.partial:
        return
    passing = [r for r in rows if r["passes_both_seed_rates"]]
    minimum = min((r["readings"] for r in passing), default=None)
    output = dict(criterion="Each seed separately requires at least 4500/5000 gratings with absolute error <= 20 nm on period, width and height together.",
                  coverage="Five disjoint geometry-held-out folds shared by both seeds. Overlap counts use matched geometry IDs.",
                  checks="Verified reference hashes, train/val/test geometry IDs, best validation epoch, model settings, and both train-only normalization tensors against the declared coordinates for every checkpoint.",
                  uncertainty="Per-seed Wilson intervals describe grating-level variation conditional on the fits. They do not account for model retraining or layout selection.",
                  **controls, phases=phases, layouts=rows,
                  minimum_readings_passing_both_seeds=minimum,
                  cheapest_passing_layouts=[r["name"] for r in passing if r["readings"] == minimum])
    path = HERE / "results.json"
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


if __name__ == "__main__":
    main()
