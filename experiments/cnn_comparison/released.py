"""Compare the released direct MLP and CNNs on paired simulations, with no lab inputs.

Run without arguments to check the archived results using NumPy alone. Pass --models
to repeat inference with the published weights and write a separate evaluation.
"""
import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np

from .verify import DEFAULT_RESULTS, METRICS, check_csv, per_grating

# Files in models/ at the Hugging Face revision linked in README.md.
SHA256 = {
    "mlp": "0502c893c220a4e45134bb884db512f83a20b8e79f749f5995272556de117048",
    "cnn1d_plain": "a4704a268f343ecf9e158b9ad8777b512601c163c0bd0826eb0f418c7d122eef",
    "cnn1d": "3708b428257b6116ec2ff4ac67321791369185b78e9e35d4341f70c5aae9edd3",
    "cnn1d_ensemble": "f5270d0b1cc9ce3c516c481da53bf3103a453dba9a8f29c45edbee049bf14dac",
}
CONDITIONS = ("clean", "bench_seed7")


def scores(data):
    """Require exactly the same test set and order as the filter-direction study."""
    with np.load(DEFAULT_RESULTS / "held_out.npz", allow_pickle=False) as ref:
        for key in ("ids", "truth"):
            np.testing.assert_array_equal(data[key], ref[key])
    if set(data) != set(SHA256) | {"ids", "truth"}:
        raise ValueError("Expected one prediction array per released model")
    rows = {}
    for name in SHA256:
        predictions = data[name]
        if predictions.shape != (2, 500, 3) or not np.isfinite(predictions).all():
            raise ValueError(f"Invalid clean and bench predictions for {name}")
        for condition, pred in zip(CONDITIONS, predictions):
            rows[name, condition] = per_grating(pred[None], data["truth"]).mean(axis=0)
    return rows


def verify(folder=DEFAULT_RESULTS):
    with np.load(folder / "released.npz", allow_pickle=False) as data:
        rows = scores(data)
    check_csv(folder / "released.csv", ("model", "input"), METRICS, rows)
    print(f"Verified {len(rows)} released MLP and CNN scores on 500 matched simulations.")


def evaluate(models, out):
    import torch

    import cnn
    import helpers
    import mlp

    paths = {name: models / f"{name}.pt" for name in SHA256}
    for name, path in paths.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256[name]:
            raise ValueError(
                f"{path} does not match the published checkpoint. See the pinned revision in README.md."
            )

    sim = helpers.load_simulations()
    maps = torch.as_tensor(sim["maps"], device=helpers.DEVICE)
    train, _, test = helpers.split(len(maps))
    mean, std = helpers.pixel_statistics(maps[train])
    clean = maps[test]
    torch.manual_seed(7)
    bench = helpers.process_maps(clean, **helpers.BENCH)
    data = {"ids": test, "truth": sim["params"][test]}

    # Single-model checkpoints store target limits and grid coordinates as NumPy arrays.
    allowed = [np._core.multiarray._reconstruct, np.ndarray, np.dtype]
    allowed += [type(np.dtype(kind)) for kind in ("float32", "float64", "int32", "int64")]
    with torch.no_grad(), torch.serialization.safe_globals(allowed):
        for name, path in paths.items():
            if name == "cnn1d_ensemble":
                model = cnn.load_ensemble(path)
                for member in model.members:
                    torch.testing.assert_close(member.pixel_mean, mean, rtol=0, atol=1e-6)
                values = [model(x)[0].cpu().numpy() for x in (clean, bench)]
            else:
                state = torch.load(path, map_location="cpu", weights_only=True)
                net = mlp.GeometryMLP if name == "mlp" else cnn.GeometryCNN
                model = net(mean.clone(), std.clone()).to(helpers.DEVICE)
                model.load_state_dict(state["weights"])
                model.eval()
                torch.testing.assert_close(model.pixel_mean, mean, rtol=0, atol=1e-6)
                values = [mlp.predict_nm(model, x, state["lo"], state["hi"])[0] for x in (clean, bench)]
            data[name] = np.stack(values)

    rows = scores(data)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "released.npz", **data)
    with (out / "released.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["model", "input", *METRICS])
        for key, row in rows.items():
            writer.writerow([*key, *row])
    verify(out)
    print(f"Saved predictions and scores in {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, help="Directory containing the four released .pt files")
    args = parser.parse_args()
    if args.models is None:
        verify()
    else:
        evaluate(args.models, Path("runs/cnn_comparison/released"))
