"""Evaluate all axes on one held-out split, with paired instrument realizations."""

import argparse
import csv
import hashlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from . import helpers
from .ensemble import SCHEDULES, orient
from .models import Direct, SINGLES, decode, make_model, series
from .train import predict_nm
from .verify import METRICS, PAIRS

REFERENCE_SHA256 = "decc9a8cc3b6e321d275aae100442954bbcd367f56a70955aa5f8477ec0d17de"


def reference(path):
    """Load the original 2D weights with grid and range metadata from the published file."""
    if hashlib.sha256(path.read_bytes()).hexdigest() != REFERENCE_SHA256:
        raise ValueError("The reference must be the published cnn.pt described in the README.")
    types = [np._core.multiarray._reconstruct, np.ndarray, np.dtype]
    types += [type(np.dtype(t)) for t in ("float32", "float64", "int32", "int64")]
    with torch.serialization.safe_globals(types):
        state = torch.load(path, map_location="cpu", weights_only=True)
    np.testing.assert_array_equal(state["wavelengths"], helpers.WAVELENGTHS)
    np.testing.assert_array_equal(state["angles"], helpers.ANGLES)
    for key, bound in zip(("lo", "hi"), helpers.box_limits()):
        np.testing.assert_array_equal(state[key], bound)
    return state["weights"]


def checkpoint(path, splits):
    state = torch.load(path, map_location="cpu", weights_only=True)
    for key, indices in zip(("train", "valid", "test"), splits):
        np.testing.assert_array_equal(state[key].numpy(), indices)
    return state


def load_direct(folder, axis, seed, splits):
    state = checkpoint(folder / f"{axis}_seed{seed}.pt", splits)
    if (
        state["seed"] != seed
        or state.get("angle_axis", False) != (axis == "angle")
        or state["schedule"][:3] != SCHEDULES[seed]
    ):
        raise ValueError(f"Mismatched configuration for {axis} seed {seed}")
    net = Direct([302 if axis == "angle" else 82], SCHEDULES[seed][0])
    net.load_state_dict(state["weights"])
    net.to(helpers.DEVICE, memory_format=torch.channels_last).eval()
    mu, scale = state["mu"].to(helpers.DEVICE), state["scale"].to(helpers.DEVICE)

    def predict(x):
        z = (series(x, "wave") - mu) / scale
        return decode(net(orient(z, axis))).cpu().numpy()

    return predict


def report(results, truth, ids, out):
    out.mkdir(parents=True, exist_ok=True)
    rows = {}
    for name, p in results.items():
        if p.shape != (11, 500, 3) or not np.isfinite(p).all():
            raise ValueError(f"Invalid predictions for {name}")
        for condition, arr in [("clean", p[:1]), ("bench", p[1:])]:
            err = np.abs(arr - truth)
            worst = err.max(axis=2)
            stats = [
                err.mean((0, 2)),
                *err.mean(0).T,
                *[(worst <= t).mean(axis=0) * 100 for t in (5, 10, 20)],
            ]
            rows[name, condition] = np.stack(stats, axis=1)
    np.savez_compressed(out / "held_out.npz", ids=ids, truth=truth, **results)
    with (out / "metrics.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "input", *METRICS])
        for (name, condition), row in rows.items():
            avg = row.mean(0)
            writer.writerow([name, condition, *avg])
            print(f"{name:14} {condition:5}   MAE {avg[0]:5.2f} nm   within 20 nm {avg[-1]:5.2f}%")
    # One sample per geometry. Preserve the same bench draws for every model.
    resample = np.random.default_rng(312).integers(0, len(ids), (10000, len(ids)))
    with (out / "paired.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["input", "a", "b", "metric", "b_minus_a", "ci_low", "ci_high"])
        for condition in ("clean", "bench"):
            for a, b in PAIRS:
                if a not in results or b not in results:
                    continue
                diff = rows[b, condition] - rows[a, condition]
                for j, metric in [
                    (0, "mae_nm"),
                    (3, "height_nm"),
                    (-2, "joint_10_pp"),
                    (-1, "joint_20_pp"),
                ]:
                    d = diff[:, j]
                    ci = np.quantile(d[resample].mean(axis=1), (0.025, 0.975))
                    writer.writerow([condition, a, b, metric, d.mean(), *ci])


@torch.no_grad()
def evaluate(args):
    torch.set_num_threads(2)
    data = helpers.load_simulations()
    lo, hi = helpers.box_limits()
    maps = torch.as_tensor(data["maps"], device=helpers.DEVICE)
    tr, _, ids = splits = helpers.split(len(maps))
    clean = maps[ids]
    truth = data["params"][ids]
    mu, scale = helpers.pixel_statistics(maps[tr])
    nets = {}
    for name in SINGLES:
        if name == "main_2d" and args.reference:
            weights = reference(args.reference)
        else:
            state = checkpoint(args.models / f"{name}.pt", splits)
            if state["model"] != name:
                raise ValueError(f"Wrong model in {name}.pt")
            weights = state["weights"]
        net = make_model(name, weights["pixel_mean"], weights["pixel_std"])
        net.load_state_dict(weights)
        nets[name] = net.to(helpers.DEVICE).eval()
        torch.testing.assert_close(net.pixel_mean, mu, rtol=0, atol=1e-6)
        torch.testing.assert_close(net.pixel_std, scale, rtol=0, atol=1e-6)
    direct = {}
    if args.ensembles:
        for axis in ("wave", "angle"):
            for seed in SCHEDULES:
                direct[f"{axis}_seed{seed}"] = load_direct(args.models, axis, seed, splits)
    results = defaultdict(list)
    for draw in [None, *range(7, 17)]:
        x = clean
        if draw is not None:
            torch.manual_seed(draw)
            x = helpers.process_maps(clean, **helpers.BENCH)
        preds = {name: predict_nm(m, x, lo, hi)[0] for name, m in nets.items()}
        preds["both_64"] = (preds["wave_64"] + preds["angle_64"]) / 2
        if direct:
            preds.update({name: predict(x) for name, predict in direct.items()})
            for axis in ("wave", "angle"):
                preds[axis + "_avg"] = np.mean(
                    [preds[f"{axis}_seed{seed}"] for seed in SCHEDULES], axis=0
                )
            preds["both_avg"] = (preds["wave_avg"] + preds["angle_avg"]) / 2
        for name, pred in preds.items():
            results[name].append(pred)
    report({key: np.stack(v) for key, v in results.items()}, truth, ids, args.out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=helpers.ROOT / "models")
    parser.add_argument(
        "--reference", type=Path, help="Published cnn.pt to use instead of training the 2D baseline."
    )
    parser.add_argument(
        "--ensembles", action="store_true", help="Include the six longer runs and averages."
    )
    parser.add_argument("--out", type=Path, default=helpers.ROOT / "runs" / "evaluated")
    args = parser.parse_args()
    if args.out.resolve() == (helpers.ROOT / "results").resolve():
        parser.error("Use a separate output folder to preserve the archived results.")
    evaluate(args)
