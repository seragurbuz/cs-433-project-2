"""Train the three longer bench-augmented regression configurations for each axis."""

import argparse
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from . import helpers
from .models import Direct, encode, decode, series

# Preserve the original summation order and 25 mini-batches per epoch.
# Each schedule gives filter count, epochs and peak learning rate.
SCHEDULES = {72: (64, 400, 0.0018), 71: (48, 250, 0.0018), 73: (48, 350, 0.0014)}
BATCH = 160


def orient(z, axis):
    """Switch the normalized traces without changing the instrument's physical axes."""
    if axis == "angle":
        return z.reshape(-1, 151, 41, 2).transpose(1, 2).flatten(2).contiguous()
    return z


def fit(maps, y, splits, axis, seed, out):
    tr, va, te = splits
    width, epochs, peak = SCHEDULES[seed]
    label = f"{axis}_seed{seed}"
    path = out / (label + ".pt")
    if path.exists():
        print("Keeping", path)
        return
    torch.manual_seed(seed)
    x = series(maps, "wave")
    mu = x[tr].mean(0)
    scale = x[tr].std(0).clamp_min(0.025)

    def augment(i):
        return (series(helpers.process_maps(maps[i], **helpers.BENCH), "wave") - mu) / scale

    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(123)
        validation = orient(augment(va), axis)
    target = encode(y)
    model = Direct([302 if axis == "angle" else 82], width).to("cuda", memory_format=torch.channels_last)
    lr = torch.tensor(0.0003, device="cuda")
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, fused=True, capturable=True)
    ids = tr[:BATCH].clone()
    batch = torch.empty_like(x[:BATCH])

    def step():
        opt.zero_grad(set_to_none=True)
        pred = model(orient(batch, axis))
        loss = F.smooth_l1_loss(pred, target[ids], beta=0.08)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=True)
        opt.step()

    # Three warm-up batches precede graph capture in the original direct CNN.
    graph = torch.cuda.CUDAGraph()
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for i in tr[: 3 * BATCH].split(BATCH):
            ids.copy_(i)
            batch.copy_(augment(i))
            step()
    torch.cuda.current_stream().wait_stream(side)
    with torch.cuda.graph(graph):
        step()
    best = float("inf")
    for epoch in range(1, epochs + 1):
        lr.fill_(
            peak * min(epoch / 8, 1) * (0.015 + 0.985 * 0.5 * (1 + math.cos(math.pi * epoch / epochs)))
        )
        model.train()
        order = tr[torch.randperm(len(tr), device="cuda")]
        # Simulate blur outside the graph because its support depends on each draw.
        epoch_data = torch.cat([augment(j) for j in order.split(800)])
        for i, data in zip(order.split(BATCH), epoch_data.split(BATCH), strict=True):
            ids.copy_(i)
            batch.copy_(data)
            graph.replay()
        del epoch_data
        if epoch % 10 == 0:
            model.eval()
            with torch.no_grad():
                val = (decode(model(validation)) - y[va]).abs().mean().item()
            if not math.isfinite(val):
                raise RuntimeError("Nonfinite validation loss")
            if epoch % 50 == 0 or epoch == 10:
                print(f"{label} epoch {epoch} validation MAE {val:.3f} nm", flush=True)
            if val < best:
                best = val
                torch.save(
                    dict(
                        weights=model.state_dict(),
                        epoch=epoch,
                        schedule=SCHEDULES[seed],
                        seed=seed,
                        angle_axis=axis == "angle",
                        mu=mu,
                        scale=scale,
                        val_mae=val,
                        train=tr,
                        valid=va,
                        test=te,
                    ),
                    path.with_suffix(".tmp"),
                )
    path.with_suffix(".tmp").replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=helpers.ROOT / "models")
    parser.add_argument("--axes", nargs="+", choices=["wave", "angle"], default=["wave", "angle"])
    parser.add_argument("--seeds", type=int, nargs="+", choices=list(SCHEDULES), default=list(SCHEDULES))
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("The longer ensemble training runs require CUDA.")
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.allow_tf32 = True
    data = helpers.load_simulations()
    maps = torch.as_tensor(data["maps"], device="cuda")
    y = torch.as_tensor(data["params"], dtype=torch.float32, device="cuda")
    splits = [torch.as_tensor(k, device="cuda") for k in helpers.split(len(y))]
    for axis in args.axes:
        for seed in args.seeds:
            fit(maps, y, splits, axis, seed, args.out)


if __name__ == "__main__":
    main()
