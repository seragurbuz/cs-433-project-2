"""Compare geometry regressors on matched TE/TM transmission maps."""

import argparse
import json
from pathlib import Path

import numpy as np

from .data import split, training_data
from .inverse_model import predict, select_model, squared_distances


def load_paired_maps(root, limit):
    te = training_data(root, "TE", limit=limit)
    tm = training_data(root, "TM", limit=limit)
    for axis in ("wavelengths", "angles"):
        if not np.array_equal(te[axis], tm[axis]):
            raise ValueError(f"TE and TM must use the same {axis} grid")
    # Match dimensions explicitly and preserve TE row order for the existing split.
    te_rows = {tuple(geometry): i for i, geometry in enumerate(te["X"])}
    tm_rows = {tuple(geometry): i for i, geometry in enumerate(tm["X"])}
    if len(te_rows) != len(te["X"]) or len(tm_rows) != len(tm["X"]):
        raise ValueError("Duplicate geometries found in TE or TM")
    common = [geometry for geometry in te_rows if geometry in tm_rows]
    if len(common) < 10:
        raise ValueError("Too few matched TE/TM geometries for a test split")
    te_indices = [te_rows[geometry] for geometry in common]
    tm_indices = [tm_rows[geometry] for geometry in common]
    maps = np.stack((te["Y"][te_indices, ..., 0], tm["Y"][tm_indices, ..., 0]), axis=1)
    if not np.isfinite(maps).all() or not np.isfinite(common).all():
        raise ValueError("Paired data contains non-finite values")
    return maps, np.array(common), te["index"][te_indices]


def fit_kernel(maps, targets, rows):
    train, val, test = rows
    features = maps.reshape(len(maps), -1)
    training = features[train]
    model = select_model(training, targets[train], features[val], targets[val])
    distances = squared_distances(features[test], training)
    return {
        "nearest": targets[train][distances.argmin(axis=1)],
        "kernel": predict(features[test], model),
    }


def build_cnn(channels, *, wavelength_stride=2):
    from torch import nn

    return nn.Sequential(
        nn.Conv2d(channels, 12, (7, 3), stride=(wavelength_stride, 1), padding=(3, 1)),
        nn.BatchNorm2d(12), nn.GELU(), nn.AvgPool2d(2),
        nn.Conv2d(12, 24, 3, padding=1), nn.BatchNorm2d(24), nn.GELU(), nn.AvgPool2d(2),
        nn.Conv2d(24, 32, 3, padding=1), nn.BatchNorm2d(32), nn.GELU(),
        nn.AdaptiveAvgPool2d((8, 5)), nn.Flatten(),
        nn.Linear(32 * 8 * 5, 64), nn.GELU(), nn.Dropout(0.15), nn.Linear(64, 3),
    )


def fit_cnn(maps, targets, rows, args, checkpoint, *, height_weight=1.0, wavelength_stride=2,
            coordinates=None):
    import torch
    from torch import nn

    train, val, test = rows
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"CNN device: {device}", flush=True)
    coordinates = None if coordinates is None else torch.from_numpy(coordinates).to(device)
    channels = maps.shape[1] + (0 if coordinates is None else len(coordinates))
    model = build_cnn(channels, wavelength_stride=wavelength_stride)
    model = model.to(device=device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    loss_fn = nn.SmoothL1Loss(reduction="mean" if height_weight == 1 else "none")
    loss_weights = torch.tensor([1.0, 1.0, height_weight], device=device)
    images = torch.from_numpy(maps)
    mean = targets[train].mean(axis=0)
    scale = targets[train].std(axis=0)
    scale[scale == 0] = 1
    labels = torch.from_numpy(((targets - mean) / scale).astype(np.float32))
    best_error = float("inf")
    rng = np.random.default_rng(args.seed)

    def run_batches(indices, training):
        model.train(training)
        outputs = []
        with torch.set_grad_enabled(training):
            for start in range(0, len(indices), args.batch_size):
                batch = indices[start:start + args.batch_size]
                images_batch = images[batch].to(device=device, memory_format=torch.channels_last)
                if coordinates is not None:
                    images_batch = torch.cat((images_batch, coordinates.expand(len(batch), -1, -1, -1)), dim=1)
                    images_batch = images_batch.contiguous(memory_format=torch.channels_last)
                predicted = model(images_batch)
                if training:
                    optimizer.zero_grad()
                    loss = loss_fn(predicted, labels[batch].to(device))
                    if height_weight != 1:
                        loss = (loss * loss_weights).mean()
                    loss.backward()
                    optimizer.step()
                else:
                    outputs.append(predicted.cpu().numpy())
        if not training:
            return np.concatenate(outputs)

    for epoch in range(1, args.epochs + 1):
        run_batches(rng.permutation(train), training=True)
        error = np.abs(run_batches(val, training=False) - labels[val].numpy()).mean()
        print(f"  epoch {epoch:2d} | validation scaled MAE {error:.4f}", flush=True)
        if error < best_error:
            best_error = error
            best_epoch = epoch
            best_weights = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        if epoch - best_epoch >= args.patience:
            break

    model.load_state_dict(best_weights)
    torch.save({"state_dict": best_weights, "channels": channels, "epoch": best_epoch,
                "wavelength_stride": wavelength_stride,
                "coordinates": None if coordinates is None else coordinates.cpu(),
                "target_mean": mean.tolist(), "target_scale": scale.tolist()}, checkpoint)
    return {"cnn": run_batches(test, training=False) * scale + mean}


def summarize(predictions, targets, tolerance):
    error = np.abs(predictions - targets)
    return {
        "mae_nm": error.mean(axis=0).tolist(),
        "median_nm": np.median(error, axis=0).tolist(),
        "within_tolerance_pct": (100 * (error <= tolerance).mean(axis=0)).tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("Dataset"))
    parser.add_argument("--limit", type=int, default=700, help="First N simulations (default 700)")
    parser.add_argument("--output", type=Path, default=Path("runs/ridge/comparison"))
    parser.add_argument("--method", choices=("kernel", "cnn"), required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--tolerance", type=float, default=25, help="Absolute error threshold in nm")
    args = parser.parse_args()
    if min(args.epochs, args.patience, args.batch_size, args.threads) < 1 or args.tolerance <= 0:
        parser.error("epochs, patience, batch size, threads and tolerance must be positive")

    maps, targets, geometry_indices = load_paired_maps(args.root, args.limit)
    split_input = dict(X=targets, Y=np.arange(len(targets)), index=geometry_indices)
    train, val, test = (part["Y"] for part in split(split_input, seed=args.seed))
    rows = (train, val, test)
    print("Matched train / validation / test geometries:", *(len(part) for part in rows), flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    results = {}
    for name, channels in (("TE", slice(0, 1)), ("TM", slice(1, 2)), ("TE+TM", slice(None))):
        print(f"\n{name}", flush=True)
        inputs = maps[:, channels]
        if args.method == "kernel":
            predictions = fit_kernel(inputs, targets, rows)
        else:
            checkpoint = args.output / f"cnn_{name.lower().replace('+', '_')}.pt"
            predictions = fit_cnn(inputs, targets, rows, args, checkpoint)
        results[name] = {key: summarize(values, targets[test], args.tolerance)
                         for key, values in predictions.items()}
        for key, metrics in results[name].items():
            print(f"  {key} test MAE [P, w, h] (nm): {np.round(metrics['mae_nm'], 2)}", flush=True)

    report = dict(seed=args.seed, tolerance_nm=args.tolerance, test_indices=geometry_indices[test].tolist(),
                  test_count=len(test), metrics=results)
    output = args.output / f"{args.method}_results.json"
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nSaved {output}")


if __name__ == "__main__":
    main()
