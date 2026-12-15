"""Compare Gaussian noise augmentation on a direct CNN using paired TE and TM scans."""
import csv

import numpy as np
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import torch
from torch import nn
from torch.nn import functional as F

from experiments.sparse_cnn.baseline.common import REPEATS, ROOT, TEST_SIGMA, eval_views, load_data, measurement_augment
from experiments.sparse_cnn.baseline.direct import BATCH_SIZE, EPOCHS, build_model, feasible_dimensions


OUTPUT = ROOT / "results/gaussian_resnet"


def input_tensor(values, scaler):
    scaled = scaler.transform(values).astype(np.float32, copy=False)
    # Every input channel is one (polarization, angle) trace across wavelength.
    return torch.from_numpy(scaled).reshape(-1, 2, 61, 9).permute(0, 1, 3, 2).reshape(-1, 18, 61)


def fit_and_score(recipe, train, query, raw, geometry, views):
    torch.manual_seed(42)
    x, y = raw[train], geometry[train]
    scaler = StandardScaler().fit(x)
    clean = input_tensor(x, scaler)
    p, w, h = y.T
    coords = np.column_stack((p, w/p, h))
    target_scaler = StandardScaler().fit(coords)
    target = torch.as_tensor(target_scaler.transform(coords), dtype=torch.float32)
    model = build_model("direct_resnet1d")
    # The established single-polarization convolution takes nine angular channels.
    model[0] = nn.Conv1d(18, 20, kernel_size=5, padding=2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.002)
    shuffle = torch.Generator().manual_seed(42)
    transform = measurement_augment(x, y, "BOTH", recipe, seed=4331220) if recipe != "baseline" else None
    for epoch in range(EPOCHS):
        inputs = clean if transform is None else input_tensor(transform(x, y)[0], scaler)
        for batch in torch.randperm(len(train), generator=shuffle).split(BATCH_SIZE):
            optimizer.zero_grad(set_to_none=True)
            loss = F.smooth_l1_loss(model(inputs[batch]), target[batch], beta=.5)
            loss.backward()
            optimizer.step()
        if (epoch + 1) % 25 == 0:
            print(f"{recipe}: epoch {epoch+1}/{EPOCHS}", flush=True)
    model.eval()
    predictions = {}
    with torch.inference_mode():
        for name, view in views.items():
            estimate = model(input_tensor(view, scaler)).numpy()
            pred = feasible_dimensions(target_scaler.inverse_transform(estimate))
            if pred.shape != (len(query), 3) or not np.isfinite(pred).all():
                raise ValueError("Invalid test predictions")
            predictions[name] = pred
    return predictions


def main():
    geometry, features, ids = load_data()
    train, val, query = (ids[key] for key in ("train_large", "val", "test"))
    partitions = np.concatenate((train, val, query))
    if np.unique(partitions).size != len(partitions):
        raise ValueError("Training, validation, and evaluation partitions overlap")
    raw = features["BOTH"]
    views = eval_views("BOTH", query, raw[query])
    OUTPUT.mkdir(parents=True, exist_ok=True)
    scores = []
    torch.set_num_threads(2)
    with threadpool_limits(limits=1, user_api="blas"):
        for recipe in ("baseline", "gauss010"):
            predictions = fit_and_score(recipe, train, query, raw, geometry, views)
            destination = OUTPUT / f"prospective_0_BOTH_{recipe}.npz"
            temp = destination.with_suffix(".tmp")
            with temp.open("wb") as stream:
                np.savez_compressed(stream, train_ids=train, val_ids=val, geometry_id=query, **predictions)
            temp.replace(destination)
            conditions = {"clean": ["clean"]}
            conditions.update({f"sigma{level}": [f"sigma{level}_r{r}" for r in REPEATS] for level in TEST_SIGMA})
            for condition, names in conditions.items():
                errors = np.abs(np.stack([predictions[n] for n in names]) - geometry[query]).astype(np.float64)
                joint = errors.max(axis=2) <= 20
                row = dict(recipe=recipe, condition=condition, geometries=len(query), realizations=len(names),
                           joint_within20_percent=joint.mean()*100, mean_mae_nm=errors.mean())
                row.update(dict(zip(("period_mae_nm", "width_mae_nm", "height_mae_nm"),
                                    errors.mean(axis=(0, 1)), strict=True)))
                scores.append(row)
    with (OUTPUT / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=scores[0])
        writer.writeheader()
        writer.writerows(scores)


if __name__ == "__main__":
    main()
