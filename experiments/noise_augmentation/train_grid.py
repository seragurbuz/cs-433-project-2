"""Run the original default Direct CNN unchanged on new training grids/noise settings."""
import argparse
from pathlib import Path
from types import SimpleNamespace
import torch
from experiments.sparse_cnn import train as base
from experiments.shared.cv_split import fold_ids

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
# Steps on the original sparse grid, preserving both endpoints.
GRIDS = {"full": (1, 1), "wl31": (2, 1), "ang5": (1, 2),
         "wl21": (3, 1), "ang3": (1, 4), "both": (2, 2)}
CONFIG = {k: (k, .006) for k in GRIDS if k != "full"}
CONFIG.update(none=("full", 0.), gauss2=("full", .02))


def project(x, key):
    dw, da = GRIDS[key]
    z = x.reshape(-1, 61, 9, 2)[:, ::dw, ::da]
    return z.flatten(2).contiguous()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="*", default=list(CONFIG))
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.allow_tf32 = True
    (x,), y = base.load("sparse")
    for key in args.runs:
        grid, noise = CONFIG[key]
        inputs = project(x, grid)
        base.ROOT = RUNS / key
        print(key, inputs.shape, flush=True)
        settings = SimpleNamespace(mode="sparse", seed=71, width=48, epochs=250,
                                   lr=.0018, noise=noise, validation_only=False)
        for split in fold_ids(len(y)):
            base.train([inputs], y, *split, settings)
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
