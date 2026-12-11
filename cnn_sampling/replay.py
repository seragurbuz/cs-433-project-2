"""Replay a sampling grid from the original simulated TE/TM maps on CPU."""

import argparse
import csv
import json

import numpy as np
import torch

from .score import DIMENSIONS, TOLERANCE, verify_split
from .train import HERE, REPO, SETTINGS, base, fold_ids, indices, parse_grid, run_path
from expanded_study.prepare import verify


def inputs_for_axes(waves, angles):
    data = REPO / "expanded_study/data"
    with np.load(data / "ids.npz", allow_pickle=False) as source:
        geometry = source["geometry"]
    verify("geometry", geometry)
    maps = []
    for pol in ("TE", "TM"):
        native = np.load(data / "staging" / f"sparse_{pol}.npy", allow_pickle=False)
        verify(pol, native)
        maps.append(native.reshape(-1, 61, 9)[:, waves][:, :, angles])
    features = np.stack(maps, axis=-1).reshape(len(geometry), len(waves), 2 * len(angles))
    return torch.from_numpy(np.ascontiguousarray(features)), geometry


def inputs(nw, na):
    return inputs_for_axes(indices(nw, 61), indices(na, 9))


@torch.inference_mode()
def replay_axes(waves, angles, seed, path_for_fold, *, tolerance_nm=TOLERANCE):
    """Verify the raw data, training-only normalization and predictions for exact grid positions."""
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    features, truth = inputs_for_axes(waves, angles)
    all_ids = []
    results = []
    for fold, train, val, test in fold_ids(len(truth)):
        verify_split((train, val, test))
        path = path_for_fold(fold)
        state = torch.load(path / "best.pt", map_location="cpu", weights_only=True)
        for name, ids in zip(("train_ids", "val_ids", "test_ids"), (train, val, test)):
            np.testing.assert_array_equal(state[name].numpy(), ids)
        for key, value in vars(SETTINGS).items():
            if state["settings"][key] != (seed if key == "seed" else value):
                raise ValueError(f"Unexpected {key} in {path}")
        if state["channels"] != [2 * len(angles)]:
            raise ValueError(f"Unexpected channel count in {path}")
        center, scale = state["centers"][0], state["scales"][0]
        reference = features[train]
        recomputed = (reference.mean(0), reference.std(0).clamp_min(0.025))
        for stored, checked in zip((center, scale), recomputed):
            torch.testing.assert_close(stored, checked, rtol=5e-6, atol=1e-6)
        net = base.Direct(state["channels"], state["settings"]["width"])
        net.load_state_dict(state["weights"])
        net.eval()
        test_features = (features[test] - center) / scale
        cpu = torch.cat(
            [base.decode(net(batch)) for batch in test_features.split(200)]
        ).numpy()
        with (path / "test.csv").open(newline="") as file:
            rows = list(csv.DictReader(file))
        np.testing.assert_array_equal(
            [int(row["fold"]) for row in rows], np.full(len(test), fold)
        )
        np.testing.assert_array_equal([int(row["geometry_id"]) for row in rows], test)
        stored = np.array([[float(row[key]) for key in DIMENSIONS] for row in rows])
        if not np.isfinite(cpu).all() or not np.isfinite(stored).all():
            raise ValueError(f"Nonfinite predictions in fold {fold}")
        cpu_pass = np.all(abs(cpu - truth[test]) <= tolerance_nm, axis=1)
        saved_pass = np.all(abs(stored - truth[test]) <= tolerance_nm, axis=1)
        all_ids.extend(test)
        results.append(
            {
                "fold": fold,
                "n": len(test),
                "cpu_pass": int(cpu_pass.sum()),
                "saved_pass": int(saved_pass.sum()),
                "changed_pass_status_ids": test[cpu_pass != saved_pass].tolist(),
                "max_abs_prediction_difference_nm": float(abs(cpu - stored).max()),
            }
        )
    np.testing.assert_array_equal(np.sort(all_ids), np.arange(5000))
    return {
        "wavelength_count": len(waves),
        "angle_count": len(angles),
        "seed": seed,
        "wavelength_indices": list(map(int, waves)),
        "angle_indices": list(map(int, angles)),
        "n": len(all_ids),
        "cpu_threads": torch.get_num_threads(),
        "torch_version": str(torch.__version__),
        "cpu_pass": sum(row["cpu_pass"] for row in results),
        "saved_pass": sum(row["saved_pass"] for row in results),
        "max_abs_prediction_difference_nm": max(
            row["max_abs_prediction_difference_nm"] for row in results
        ),
        "folds": results,
    }


def replay(nw, na, seed):
    return replay_axes(indices(nw, 61), indices(na, 9), seed,
                       lambda fold: run_path(nw, na, fold, seed=seed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", type=parse_grid, required=True)
    parser.add_argument("--seed", type=int, default=71)
    args = parser.parse_args()
    nw, na = args.grid
    output = replay(nw, na, args.seed)
    path = HERE / f"replay_w{nw}_a{na}_s{args.seed}.json"
    staged = path.with_suffix(".json.tmp")
    staged.write_text(
        json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    staged.replace(path)
    print(
        f'CPU {output["cpu_pass"]}/{output["n"]}, saved {output["saved_pass"]}/{output["n"]}, '
        f'maximum absolute prediction difference {output["max_abs_prediction_difference_nm"]:.6f} nm'
    )
