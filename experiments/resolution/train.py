"""Train the vanilla transmission CNN on near-uniform subsets of its native input grid."""

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch

from experiments.sparse_cnn import train as base
from experiments.shared.cv_split import fold_ids

HERE = Path(__file__).resolve().parent
REPO = HERE.parent

SETTINGS = SimpleNamespace(mode="sparse", seed=71, width=48, epochs=250,
                           lr=.0018, noise=.006, validation_only=False)


def indices(count, native):
    if not 1 <= count <= native:
        raise ValueError(f"Cannot select {count} points from {native}")
    if count == 1:
        return np.array([native // 2])
    return np.rint(np.linspace(0, native - 1, count)).astype(np.int64)


def run_path(nw, na, fold, *, seed=71):
    if seed == 71 and (nw, na) == (61, 9):
        parent = REPO / "sparse_cnn"
    else:
        parent = HERE / "runs" / f"w{nw}_a{na}"
    return parent / f"sparse_{seed}" / f"fold{fold}"


def complete(path, split):
    required = ("val.csv", "test.csv", "best.pt", "history.csv")
    if not all((path / name).is_file() for name in required):
        return False
    with (path / "history.csv").open(newline="") as file:
        history = list(csv.DictReader(file))
    if not history or int(history[-1]["epoch"]) != SETTINGS.epochs:
        return False
    for filename, ids in (("val.csv", split[2]), ("test.csv", split[3])):
        with (path / filename).open(newline="") as file:
            saved = np.array([int(row["geometry_id"]) for row in csv.DictReader(file)])
        if not np.array_equal(saved, ids):
            return False
    return True


def train_grid(full, y, nw, na, splits, *, seed=71):
    if nw < 2:
        raise ValueError("The vanilla wavelength pooling layer requires at least two wavelengths")
    wave = torch.as_tensor(indices(nw, 61), device=full.device)
    angle = torch.as_tensor(indices(na, 9), device=full.device)
    x = full.reshape(-1, 61, 9, 2).index_select(1, wave).index_select(2, angle).flatten(2)
    settings = SimpleNamespace(**(vars(SETTINGS) | {"seed": seed}))
    for split in splits:
        fold = split[0]
        target = run_path(nw, na, fold, seed=seed)
        if complete(target, split):
            print(f"Reusing {nw}x{na} fold {fold}", flush=True)
            continue
        if target.exists():
            raise RuntimeError(f"Incomplete existing result at {target}")
        if not target.is_relative_to(HERE / "runs"):
            raise RuntimeError(f"Missing original full-grid baseline at {target}")
        # Publish a fold only after the original training schedule and both evaluations finish.
        target.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=target.parent) as tmp:
            base.ROOT = Path(tmp)
            print(f"Training {nw}x{na} fold {fold}", flush=True)
            base.train([x], y, *split, settings)
            staged = base.ROOT / f"sparse_{seed}" / target.name
            if not complete(staged, split):
                raise RuntimeError(f"Incomplete training for {nw}x{na} fold {fold}")
            try:
                staged.rename(target)
            except FileExistsError:
                if not complete(target, split):
                    raise
        torch.cuda.empty_cache()


def parse_grid(text):
    try:
        nw, na = map(int, text.lower().split("x"))
    except ValueError as error:
        raise argparse.ArgumentTypeError("Expected wavelengths x angles, e.g. 33x5") from error
    if not (2 <= nw <= 61 and 1 <= na <= 9):
        raise argparse.ArgumentTypeError("Use 2–61 wavelengths and 1–9 angles")
    return nw, na


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grids", nargs="+", type=parse_grid, required=True)
    parser.add_argument("--folds", nargs="+", type=int, choices=range(1, 6), default=range(1, 6))
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.allow_tf32 = True
    (full,), y = base.load("sparse")
    splits = [split for split in fold_ids(len(y)) if split[0] in args.folds]
    for nw, na in dict.fromkeys(args.grids):
        train_grid(full, y, nw, na, splits)


if __name__ == "__main__":
    main()
