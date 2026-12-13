"""Dataset of a-Si:H ridge gratings with the ridge INDEX sampled too, on the grid of the measurements meas5/meas6.

Each sample: geometry (P, w, h) as in config.py, plus the index deviation from the reference table
    n(lambda) = n_table(lambda) + a + b ((1100 / lambda)^2 - 1),   k(lambda) = k_scale * k_table(lambda)
and the zero-order transmission T for TE and TM on 600-1200 nm (4 nm) x 0-80 deg (2 deg).

Output: Dataset_index/aSiH/chunk_XXXX.npz, CHUNK samples each, with
    params [n, 6] = P, w, h (nm), a, b, k_scale;   T [n, 2, n_lambda, n_theta] float32 (TE, TM)
    wavelengths, angles, names.
An interrupted run resumes: existing chunks are kept. Same seed -> same parameters.
Run:  .venv\\Scripts\\python.exe simulator\\generate_index_dataset.py [N] [--box=focused]
"""
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent          # the project folder: the datasets are written there
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ["RIDGE_MATERIAL"] = "aSiH"
import config  # noqa: E402
from ridges import backend, sampling, solvers  # noqa: E402

BOXES = {                                   # P (nm), w/P, h (nm); each box contains the next one
    "medium": ((200, 600), (0.30, 0.80), (200, 900)),
    "focused": ((250, 400), (0.40, 0.80), (300, 600)),
    "narrow": ((280, 340), (0.55, 0.75), (400, 500)),
}
BOX = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--box=")), "focused" if "--focused" in sys.argv
           else None)
FOCUSED = BOX is not None
args = [a for a in sys.argv[1:] if not a.startswith("--")]
N = int(args[0]) if args else 5000
CHUNK = 100
SEED = 1                                   # not 0: other geometries than the main dataset
WAVELENGTHS = np.arange(600, 1201, 4.0)     # 151 points, the range of meas5/meas6
ANGLES = np.arange(0, 81, 2.0)              # 41 points
A_RANGE = (-0.15, 0.15)                     # index offset
B_RANGE = (-0.06, 0.06)                     # dispersion change (x 2.36 at 600 nm, x -0.16 at 1200 nm)
K_RANGE = (0.5, 2.0)                        # absorption scale (k matters below ~700 nm only)
NAMES = ["P", "w", "h", "a", "b", "k_scale"]
OUT = ROOT/(f"Dataset_index_{BOX}" if FOCUSED else "Dataset_index")/"aSiH"
FOCUS_P, FOCUS_FILL, FOCUS_H = BOXES[BOX] if FOCUSED else (None, None, None)
BOX_SEED = {"focused": 0, "medium": 10, "narrow": 20}.get(BOX, 0)   # focused keeps the seed it was generated with


def parameters(n):
    """Sample n rows of (P, w, h, a, b, k_scale) from the selected parameter box."""
    if FOCUSED:
        rng = np.random.default_rng(SEED + 1 + BOX_SEED)
        geo = []
        while len(geo) < n:
            P, f, h = rng.uniform(*FOCUS_P), rng.uniform(*FOCUS_FILL), rng.uniform(*FOCUS_H)
            if min(f*P, P - f*P) >= config.MIN_FEATURE_NM:           # ridge and gap both fabricable
                geo.append((P, f*P, h))
        geo = np.array(geo)
    else:
        geo = sampling.sample_geometries(n, config.PERIOD_NM, config.FILL_FACTOR, config.HEIGHT_NM,
                                     config.MIN_FEATURE_NM, SEED)
    rng = np.random.default_rng(SEED + 100 + FOCUSED + BOX_SEED)
    idx = np.stack([rng.uniform(*A_RANGE, n), rng.uniform(*B_RANGE, n), rng.uniform(*K_RANGE, n)], 1)
    return np.concatenate([geo, idx], 1)


def main():
    """Generate or resume paired TE/TM transmission chunks with a varying ridge index."""
    OUT.mkdir(parents=True, exist_ok=True)
    backend.use_gpu(config.USE_GPU)
    problem = solvers.Problem(config).on_grid(WAVELENGTHS, ANGLES)
    problem.polarizations = ("TE", "TM")
    base = problem.n_ridge
    disp = (1100/WAVELENGTHS)**2 - 1
    params = parameters(N)
    start = time.time()
    done = 0
    for c in range(0, N, CHUNK):
        path = OUT/f"chunk_{c//CHUNK:04d}.npz"
        if path.exists():
            continue
        block = params[c:c + CHUNK]
        T = np.empty((len(block), 2, len(WAVELENGTHS), len(ANGLES)), np.float32)
        for i, (P, w, h, a, b, ks) in enumerate(block):
            problem.n_ridge = (base.real + a + b*disp) - 1j*ks*(-base.imag)
            # run, not run_safely: its RCWA patch would rebuild the index from the table. A rare NaN (modal root not
            # found) is kept as NaN; the notebook drops those samples.
            T[i] = problem.run("modal", (P, w, h), orders=(0,))[3][..., 0]
        np.savez(path, params=block, T=T, wavelengths=WAVELENGTHS, angles=ANGLES, names=NAMES)
        done += len(block)
        rate = (time.time() - start)/done
        print(f"{c + len(block)}/{N}  ({rate:.2f} s per sample, about {rate*(N - c - len(block))/60:.0f} min left)",
              flush=True)


if __name__ == "__main__":
    main()
