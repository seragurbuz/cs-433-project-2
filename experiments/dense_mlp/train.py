"""Train the paired pointwise transmission MLP for 100 complete, shuffled epochs."""

import argparse
import csv
import json
import math
import os
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from . import DATA, RUNS
from .model import ANGLES, WAVES, build, encode_geometry, optical_grid
from .prepare import split_ids, verify_array


EPOCHS, BATCH = 100, 3072
MAX_LR, MIN_LR = .0017, .000102


def write_checkpoint(path, payload):
    """Replace the checkpoint only after the new file has been written."""
    temp = path.with_suffix(".tmp")
    torch.save(payload, temp)
    os.replace(temp, path)


def write_history(path, history):
    """Write the completed epochs to CSV, then replace the previous file."""
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)
    os.replace(temp, path)


def load_partition(data, ids, geometry, device, *, wavelengths=WAVES):
    """Load normalized geometries and [gratings * optical points, 2] targets.

    The targets are grouped by grating, then by wavelength and angle.
    The two columns hold TE and TM transmission fractions.
    """
    units = encode_geometry(torch.as_tensor(geometry[ids], dtype=torch.float32, device=device))
    maps = []
    shape = (len(geometry), len(wavelengths), len(ANGLES))
    for name in ("TE", "TM"):
        source = np.load(data / (name + ".npy"), mmap_mode="r", allow_pickle=False)
        if source.shape != shape or source.dtype != np.float32:
            raise ValueError(f"Expected a float32 array of shape {shape} for {name}")
        maps.append(torch.from_numpy(source[ids]).to(device).reshape(len(ids), -1))
    return units, torch.stack(maps, -1).contiguous().view(-1, 2)


@torch.inference_mode()
def validation(model, units, target, coords):
    """Score the full validation grid in chunks and return joint MSE and TE/TM RMSEs."""
    error = torch.zeros(2, dtype=torch.float64, device=target.device)
    for start in range(0, len(target), 32768):
        flat = torch.arange(start, min(start + 32768, len(target)), device=target.device)
        pred = model(units[flat // len(coords)], coords[flat % len(coords)])
        error.add_((pred - target[start:start+len(flat)]).square().sum(0, dtype=torch.float64))
    channel_mse = (error / len(target)).cpu().numpy()
    return float(channel_mse.mean()), *map(float, np.sqrt(channel_mse))


def train(data, output, *, wavelengths=WAVES, shuffle_on_cpu=False):
    """Train on the selected wavelength grid and resume from the latest saved CUDA run."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this run")
    torch.set_float32_matmul_precision("high")
    torch.set_num_threads(2)
    torch.manual_seed(42)
    device = torch.device("cuda")
    split = split_ids()
    checkpoints = output / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    points = len(wavelengths) * len(ANGLES)
    train_size = len(split["train"]) * points
    batches, tail = divmod(train_size, BATCH)
    updates = batches + bool(tail)
    total_steps = updates * EPOCHS
    config = dict(architecture="plain", layers=[5,128,128,128,128,2], epochs=EPOCHS, batch_size=BATCH,
                  samples_per_epoch=train_size, steps_per_epoch=updates, training_steps=total_steps,
                  sampling="one uniform permutation without replacement of all training grating/coordinate pairs per epoch",
                  validation="all TE/TM points on all 500 validation geometries at each epoch",
                  selection="minimum full validation optical MSE; earliest tie",
                  train_size=len(split["train"]), val_size=len(split["val"]), test_size=len(split["test"]),
                  init_seed=42, shuffle_seed=433, optimizer="AdamW (fused)", lr_start=MAX_LR,
                  lr_min=MIN_LR, weight_decay=.0001, betas=[.9,.999], eps=1e-8,
                  schedule="cosine per optimizer update", loss="joint mean squared transmission error",
                  aug="none", dtype="float32", matmul_precision="high", torch_version=str(torch.__version__),
                  device_name=torch.cuda.get_device_name())
    if not np.array_equal(wavelengths, WAVES):
        config["wavelengths_nm"] = wavelengths.tolist()
    if shuffle_on_cpu:
        config["shuffle_device"] = "cpu"
    config_path = output / "config.json"
    if config_path.exists():
        if json.loads(config_path.read_text()) != config:
            raise RuntimeError("Saved run configuration differs")
    else:
        config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    geometry = np.load(data / "geometry.npy", allow_pickle=False)
    # Each split ID refers to a row in the pinned 5,000-geometry release.
    verify_array(geometry, "geometry")
    units, target = load_partition(data, split["train"], geometry, device, wavelengths=wavelengths)
    val_units, val_target = load_partition(data, split["val"], geometry, device, wavelengths=wavelengths)
    coords = optical_grid(SimpleNamespace(wavelengths=wavelengths, angles=ANGLES), device)
    model = build().to(device)
    lr = torch.tensor(MAX_LR, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.0001, fused=True, capturable=True)
    shuffle = torch.Generator(device="cpu" if shuffle_on_cpu else device).manual_seed(433)
    history = []
    best_epoch, best_mse = 0, math.inf
    latest = checkpoints / "last.pt"
    if latest.exists():
        state = torch.load(latest, weights_only=True, map_location="cpu")
        if state["config"] != config:
            raise ValueError("Checkpoint configuration differs")
        for key, ids in split.items():
            np.testing.assert_array_equal(state[key + "_ids"], ids)
        model.load_state_dict(state["weights"])
        optimizer.load_state_dict(state["optimizer"])
        optimizer.param_groups[0]["lr"] = lr
        # Continue the same sequence of epoch permutations after resume.
        shuffle.set_state(state["shuffling_rng"])
        history = state["history"]
        write_history(output / "history.csv", history)
        best_epoch, best_mse = state["best_epoch"], state["best_val_mse"]
    if len(history) == EPOCHS:
        print("Training is complete.", flush=True)
        return

    # CUDA graph replay reuses these buffers, updating the counters on the device.
    batch_step = torch.tensor(len(history)*updates, dtype=torch.float64, device=device)
    order = torch.empty(train_size, dtype=torch.int32, device=device)
    host_order = torch.empty(train_size, dtype=torch.int32) if shuffle_on_cpu else None
    offset = torch.zeros((), dtype=torch.int32, device=device)
    epoch_sse = torch.zeros((), dtype=torch.float64, device=device)
    full_indices = torch.arange(BATCH, dtype=torch.int32, device=device)
    tail_indices = full_indices[:tail]
    graph = None

    def optimization_step(indices):
        """Update the weights for the current batch in the shuffled epoch order."""
        flat = torch.index_select(order, 0, offset + indices)
        # A flat index selects one grating and one point on its optical grid.
        geom = torch.index_select(units, 0, flat // points)
        optical = torch.index_select(coords, 0, flat % points)
        expected = torch.index_select(target, 0, flat)
        optimizer.zero_grad(set_to_none=True)
        loss = (model(geom, optical) - expected).square().mean()
        loss.backward()
        # The update uses the zero-based step index, exactly like a cosine scheduler
        # stepped immediately after each update. Keep the LR scalar on the device.
        lr.copy_(MIN_LR + .5*(MAX_LR-MIN_LR)*(1 + torch.cos(batch_step*(math.pi/total_steps))))
        optimizer.step()
        epoch_sse.add_(loss.detach().double() * len(indices))
        batch_step.add_(1)
        offset.add_(len(indices))

    start_epoch = len(history) + 1
    elapsed_before = history[-1]["elapsed_seconds"] if history else 0.0
    torch.cuda.synchronize()
    start_run = time.perf_counter()
    for epoch in range(start_epoch, EPOCHS+1):
        started = time.perf_counter()
        if host_order is None:
            torch.randperm(train_size, generator=shuffle, out=order)
        else:
            # A wide grid can make CUDA's permutation scratch space exceed device memory.
            torch.randperm(train_size, generator=shuffle, out=host_order)
            order.copy_(host_order)
        offset.zero_()
        epoch_sse.zero_()
        warmups = 0
        if graph is None:
            # Use the first three genuine batches for library and optimizer warmup.
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(3):
                    optimization_step(full_indices)
            torch.cuda.current_stream().wait_stream(side)
            warmups = 3
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                optimization_step(full_indices)
        for _ in range(warmups, batches):
            graph.replay()
        # The captured graph expects a full batch. Run the smaller final batch directly.
        if tail:
            optimization_step(tail_indices)
        train_mse = float(epoch_sse.item() / train_size)
        if offset.item() != train_size or int(batch_step.item()) != epoch*updates:
            raise RuntimeError("Epoch sample or update count differs")
        val_mse, te, tm = validation(model, val_units, val_target, coords)
        if not all(map(math.isfinite, (train_mse, val_mse, te, tm))):
            raise FloatingPointError(f"Nonfinite loss at epoch {epoch}")
        now = time.perf_counter()
        history.append(dict(epoch=epoch, steps=epoch*updates, train_mse=train_mse, val_mse=val_mse,
                            val_te_rmse=te, val_tm_rmse=tm,
                            lr_start=MIN_LR + .5*(MAX_LR-MIN_LR)*(1+math.cos(math.pi*(epoch-1)/EPOCHS)),
                            lr_end=lr.item(), epoch_seconds=now-started,
                            elapsed_seconds=elapsed_before + now-start_run))
        improved = val_mse < best_mse
        if improved:
            best_mse, best_epoch = val_mse, epoch
        state = dict(config=config, epoch=epoch, history=history, weights=model.state_dict(),
                     optimizer=optimizer.state_dict(), shuffling_rng=shuffle.get_state(),
                     best_epoch=best_epoch, best_val_mse=best_mse,
                     **{key+"_ids":torch.from_numpy(ids) for key, ids in split.items()})
        if improved:
            write_checkpoint(checkpoints / "best.pt", state)
        if epoch == 1 or epoch % 10 == 0:
            write_checkpoint(checkpoints / f"epoch_{epoch:03d}.pt", state)
        write_checkpoint(latest, state)
        write_history(output / "history.csv", history)
        print(f"Epoch {epoch:3d}/{EPOCHS}  train {train_mse:.7f}  validation {val_mse:.7f}  "
              f"TE {te:.5f}  TM {tm:.5f}  {now-started:.1f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA,
                        help="Prepared directory containing geometry.npy, TE.npy and TM.npy")
    parser.add_argument("--output", type=Path, default=RUNS / "train",
                        help="Directory for checkpoints, training history and run configuration")
    args = parser.parse_args()
    train(args.data, args.output)
