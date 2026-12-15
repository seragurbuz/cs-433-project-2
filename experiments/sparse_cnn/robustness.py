"""Evaluate the frozen fold-1 ensemble on the dense MLP's 500 held-out gratings."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from experiments.sparse_cnn.evaluate import read
from experiments.sparse_cnn.predict import Predictor, SEEDS
from experiments.sparse_cnn.train import DATA, ROOT, NAMES
from experiments.shared.cv_split import fold_ids
from experiments.shared.prepare import AXES, POLS, REVISION, manifest, verify


def test_ids():
    ids = next(fold_ids(5000))[3][500:]
    # SHA-256 of the epoch-100 dense MLP split.npz test IDs, in archived order.
    digest = hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest()
    if digest != "66189a6a71a7bca5dcded81d05d25689f64bc0bdcbf38356b630f654abaef8c6":
        raise ValueError("Expected the 500 shared test IDs in their original order")
    return ids


def clean_reference(ids):
    """Use the three fold-1 predictions saved alongside the current checkpoints."""
    fold, _, _, test = next(fold_ids(5000))
    selected = np.isin(test, ids)
    np.testing.assert_array_equal(test[selected], ids)
    predictions = [
        read(ROOT / f"sparse_{seed}" / f"fold{fold}" / "test.csv", fold, test)[selected]
        for seed in SEEDS
    ]
    if not np.isfinite(predictions).all():
        raise ValueError("Nonfinite predictions in a fold-1 test file")
    return np.mean(predictions, axis=0)


def native_maps(args, ids, geometry):
    """Return [geometry, polarization, wavelength, angle] in linear transmission."""
    maps = np.empty((len(ids), 2, 601, 81), dtype="<f4")
    if args.native:
        for j, i in enumerate(ids):
            pair = np.load(args.native / f"{i:04d}.npy", allow_pickle=False)
            if pair.shape != maps.shape[1:]:
                raise ValueError(f"Unexpected native scan shape for ID {i}")
            maps[j] = pair
    else:
        for k, pol in enumerate(POLS):
            paths = manifest(args.source / "aSiH" / pol)
            for j, i in enumerate(ids):
                with np.load(paths[tuple(geometry[i])], allow_pickle=False) as f:
                    if f["material"].item() != "aSiH" or f["polarization"].item() != pol:
                        raise ValueError(f"Incorrect material or polarization for ID {i}")
                    np.testing.assert_array_equal(f["geometry"], geometry[i])
                    for key, axis in AXES.items():
                        np.testing.assert_array_equal(f[key], axis)
                    maps[j, k] = f["T_orders"][:, :, AXES["orders"].tolist().index(0)]
    if hashlib.sha256(maps).hexdigest() != "ec7650ebc67f8bdc49cac993129ff33d403774c50a92f506228aceba51bc1c5d":
        raise ValueError("Native TE/TM content or geometry order differs from the reference release")
    for k, pol in enumerate(POLS):
        sparse = np.load(args.staging / f"sparse_{pol}.npy", allow_pickle=False)
        verify(pol, sparse)
        np.testing.assert_array_equal(maps[:, k, ::10, ::10], sparse[ids].reshape(-1, 61, 9))
    return maps


def shift(maps, axis, delta, fix_edges=False):
    """Interpolate on the native grid. Positive offsets sample higher coordinates."""
    step = {2: 2., 3: 1.}[axis]
    centers = np.arange(0, maps.shape[axis], 10)
    neighbor = np.clip(centers + int(np.sign(delta)), 0, centers[-1])
    if fix_edges:
        neighbor[[0, -1]] = centers[[0, -1]]
    clean = maps[:, :, ::10, ::10]
    selected = maps[:, :, :, ::10] if axis == 2 else maps[:, :, ::10, :]
    return clean + np.float32(abs(delta) / step) * (np.take(selected, neighbor, axis=axis) - clean)


def thin(clean, axis, factor):
    """Mask entire rows or columns, reconstruct only from the retained measurements."""
    x = np.arange(clean.shape[axis])
    kept = x[::factor]
    if kept[-1] != x[-1]:
        raise ValueError("Spacing must retain both endpoints")
    values = np.take(clean, kept, axis=axis)
    w = ((x % factor) / factor).astype(np.float32)
    shape = [1] * clean.ndim
    shape[axis] = len(x)
    left = np.take(values, x // factor, axis=axis)
    right = np.take(values, (x + factor - 1) // factor, axis=axis)
    return left + w.reshape(shape) * (right - left)


def blur(maps, fwhm):
    """Discrete Gaussian on 2 nm samples, renormalized at the scan boundaries."""
    if fwhm == 0:
        return maps[:, :, ::10, ::10]
    sigma = fwhm / (2 * np.sqrt(8 * np.log(2)))
    radius = int(4 * sigma + .5)
    centers = np.arange(0, maps.shape[2], 10)
    out = np.zeros((len(maps), 2, len(centers), 9), dtype=np.float64)
    norm = np.zeros(len(centers))
    for off in range(-radius, radius + 1):
        idx = centers + off
        valid = (idx >= 0) & (idx < maps.shape[2])
        weight = np.exp(-.5 * (off / sigma) ** 2)
        out[:, :, valid] += weight * maps[:, :, idx[valid], ::10]
        norm[valid] += weight
    return (out / norm[None, None, :, None]).astype(np.float32)


def conditions(maps):
    clean = maps[:, :, ::10, ::10]
    yield "clean", None, clean
    for seed in range(5):
        # Generate TE first, then TM, as in dense_mlp.evaluate_noise.
        rng = np.random.default_rng(seed)
        noise = np.stack([rng.standard_normal(clean[:, k].shape, dtype=np.float32)
                          for k in range(2)], axis=1)
        for sigma in (.001, .005, .01):
            yield f"pixel_{sigma:g}", seed, clean + np.float32(sigma) * noise
        gain = np.random.default_rng(seed).standard_normal((len(clean), 1, 1, 1), dtype=np.float32)
        for sigma in (.01, .02):
            yield f"gain_{sigma:g}", seed, clean + np.float32(sigma) * (clean * gain)
    for axis, unit, offsets in [(2, "nm", (-2, -.5, .5, 2)), (3, "deg", (-.5, -.1, .1, .5))]:
        for delta in offsets:
            for fixed in (False, True):
                label = "fixed_edges" if fixed else "shift"
                yield f"{label}_{delta:+g}_{unit}", None, shift(maps, axis, delta, fixed)
        for factor in (2, 4):
            yield f"spacing_{factor * (20 if axis == 2 else 10)}_{unit}", None, thin(clean, axis, factor)
    for width in (2, 4, 8, 16):
        yield f"blur_{width}_nm", None, blur(maps, width)


def metrics(prediction, truth):
    diff = prediction.astype(np.float64) - truth
    err = np.abs(diff)
    return dict(mae_nm=err.mean(),
                **{f"{name}_mae_nm": v for name, v in zip(NAMES, err.mean(0))},
                **{f"{name}_bias_nm": v for name, v in zip(NAMES, diff.mean(0))},
                **{f"within_{t}_pct": 100 * (err.max(1) <= t).mean() for t in (5, 10, 20, 50)})


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    source = cli.add_mutually_exclusive_group(required=True)
    source.add_argument("--source", type=Path, help="Pinned release with aSiH/TE and aSiH/TM")
    source.add_argument("--native", type=Path, help="Equivalent paired float32 maps named by 4-digit geometry ID")
    cli.add_argument("--staging", type=Path, default=DATA / "staging")
    cli.add_argument("--output", type=Path, default=ROOT / "robustness")
    cli.add_argument("--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu")
    args = cli.parse_args()
    torch.set_num_threads(4)
    if args.device == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.allow_tf32 = True
    ids = test_ids()
    geometry = np.load(DATA / "ids.npz", allow_pickle=False)["geometry"]
    verify("geometry", geometry)
    truth = geometry[ids]
    reference = clean_reference(ids)
    model = Predictor("fold1", device=args.device)
    maps = native_maps(args, ids, geometry)
    predictions, runs = {}, {}
    for name, seed, values in conditions(maps):
        x = np.ascontiguousarray(values.transpose(0, 2, 3, 1)).reshape(len(ids), 61, 18)
        # Use the same normalization and decoder without clipping perturbed readings.
        batches = torch.as_tensor(x, device=args.device).split(200)
        pred = torch.cat([model.estimates(b).mean(0) for b in batches]).cpu().numpy()
        if not np.isfinite(pred).all():
            raise ValueError(f"Nonfinite prediction for {name}")
        if name == "clean":
            max_delta = float(np.abs(pred - reference).max())
            if max_delta > .25:
                raise ValueError(f"Clean predictions differ from the current fold-1 mean by {max_delta:g} nm")
        predictions[name if seed is None else f"{name}_seed{seed}"] = pred
        runs.setdefault(name, []).append(metrics(pred, truth))
    summary = {}
    for name, rows in runs.items():
        avg = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
        sd = {k: float(np.std([r[k] for r in rows], ddof=1)) for k in rows[0]} if len(rows) > 1 else None
        summary[name] = dict(mean=avg, sample_sd=sd, runs=rows)
        print(f"{name:24} {avg['mae_nm']:6.3f} nm   {avg['within_10_pct']:6.2f}%   {avg['within_20_pct']:6.2f}%")
    report = dict(count=len(ids), release=REVISION, fold=1, seeds=list(SEEDS),
                  native_sha256=hashlib.sha256(maps).hexdigest(), clean_max_delta_nm=max_delta,
                  device=args.device, torch=str(torch.__version__), numpy=np.__version__, conditions=summary)
    args.output.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(args.output / "predictions.npz", geometry_id=ids, truth_nm=truth, **predictions)
    (args.output / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
