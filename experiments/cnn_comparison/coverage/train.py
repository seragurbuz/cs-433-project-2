"""Retrain the nine wavelength CNNs for the paired coverage study on CUDA."""

import argparse
import copy
import csv
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.shared import prepare
from .. import helpers
from ..ensemble import BATCH, SCHEDULES
from ..models import Direct, decode, encode, series
from .verify import GRIDS, METRICS, PAIR_METRICS, SEEDS, scores

NOISE = {72: 0.004, 71: 0.006, 73: 0.008}


def matched_grids(data, staging):
    """Align the shared sparse arrays by geometry and check every common measurement."""
    with np.load(prepare.DATA / "ids.npz", allow_pickle=False) as ids:
        geometry = ids["geometry"]
    prepare.verify("geometry", geometry)
    lookup = {tuple(row): i for i, row in enumerate(geometry)}
    keys = list(map(tuple, data["params"]))
    if len(lookup) != len(geometry) or len(keys) != len(geometry) or set(keys) != lookup.keys():
        raise ValueError("Expected identical, unique period, width and height triples")
    order = [lookup[k] for k in keys]
    wide = np.empty((len(order), 2, 61, 9), dtype=np.float32)
    for i, pol in enumerate(prepare.POLS):
        sparse = np.load(staging / f"sparse_{pol}.npy", allow_pickle=False)
        prepare.verify(pol, sparse)
        wide[:, i] = sparse[order].reshape(len(order), 61, 9)

    dense = data["maps"]
    crop = np.ascontiguousarray(dense[:, :, ::5, ::5])
    np.testing.assert_array_equal(wide[:, :, 5:36], crop)
    return {"wide": wide, "crop": crop, "main": dense}


def fit(x, y, split, seed):
    """Use the comparison schedules with additive training noise and clean validation."""
    tr, va, te = split
    width, epochs, peak = SCHEDULES[seed]
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(seed)
    scale = x[tr].std(0).clamp_min(0.025)
    z = (x - x[tr].mean(0)) / scale
    targets = encode(y)
    net = Direct([x.shape[2]], width).to("cuda", memory_format=torch.channels_last)
    lr = torch.tensor(0.0003, device="cuda")
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01, fused=True, capturable=True)
    ids = tr[:BATCH].clone()

    def step():
        opt.zero_grad(set_to_none=True)
        batch = z[ids]
        pred = net(batch + torch.randn_like(batch) * NOISE[seed] / scale)
        loss = F.smooth_l1_loss(pred, targets[ids], beta=0.08)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, foreach=True)
        opt.step()

    # Match the three warm-up updates and graph capture of the original training run.
    graph = torch.cuda.CUDAGraph()
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for group in tr[: 3 * BATCH].split(BATCH):
            ids.copy_(group)
            step()
    torch.cuda.current_stream().wait_stream(side)
    with torch.cuda.graph(graph):
        step()

    best = math.inf
    for epoch in range(1, epochs + 1):
        cosine = 0.5 * (1 + math.cos(math.pi * epoch / epochs))
        lr.fill_(peak * min(epoch / 8, 1) * (0.015 + 0.985 * cosine))
        net.train()
        order = tr[torch.randperm(len(tr), device="cuda")]
        for group in order.split(BATCH):
            ids.copy_(group)
            graph.replay()
        if epoch % 10 == 0:
            net.eval()
            with torch.no_grad():
                mae = (decode(net(z[va])) - y[va]).abs().mean().item()
            if not math.isfinite(mae):
                raise RuntimeError("Nonfinite validation MAE")
            if mae < best:
                best, weights = mae, copy.deepcopy(net.state_dict())

    net.load_state_dict(weights)
    net.eval()
    # The original test ran in a fresh process with full float32 matrix multiplication.
    torch.set_float32_matmul_precision("highest")
    print(f"Seed {seed}: best validation MAE {best:.3f} nm", flush=True)
    with torch.no_grad():
        return decode(net(z[te])).cpu().numpy()


def save_results(out, predictions, truth, ids):
    path = out / "held_out.npz"
    np.savez_compressed(path, ids=ids, truth=truth, seeds=SEEDS, **predictions)
    with np.load(path, allow_pickle=False) as archive:
        means, paired = scores(archive)
    for name, columns, rows in [
        ("metrics.csv", ("grid", "model", *METRICS), means),
        ("paired.csv", ("a", "b", "metric", *PAIR_METRICS), paired),
    ]:
        with (out / name).open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(columns)
            for key, values in rows.items():
                writer.writerow([*key, *values])
    for grid in GRIDS:
        metrics = means[grid, "ensemble"]
        print(f"{grid}: MAE {metrics[0]:.2f} nm, joint recovery within 20 nm {metrics[-1]:.1f}%")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=helpers.RUN / "coverage")
    parser.add_argument("--staging", type=Path, default=prepare.DATA / "staging")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("The matched training runs require CUDA.")
    if args.out.exists() and any(args.out.iterdir()):
        parser.error("Choose a fresh output directory with --out.")
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = True
    data = helpers.load_simulations()
    grids = matched_grids(data, args.staging)
    y = torch.as_tensor(data["params"], dtype=torch.float32, device="cuda")
    split = [torch.as_tensor(i, device="cuda") for i in helpers.split(len(y))]
    predictions = {}
    for grid in GRIDS:
        print(f"Training on {grid}", flush=True)
        x = series(torch.as_tensor(grids[grid], device="cuda"), "wave")
        predictions[grid] = np.stack([fit(x, y, split, seed) for seed in SEEDS])
        del x
    ids = split[-1].cpu().numpy()
    args.out.mkdir(parents=True, exist_ok=True)
    save_results(args.out, predictions, data["params"][ids], ids)


if __name__ == "__main__":
    main()
