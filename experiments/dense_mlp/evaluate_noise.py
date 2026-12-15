"""Evaluate geometry recovery under simulated measurement noise on held-out TE/TM scans."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from . import DATA, RUNS
from .evaluate import geometry_metrics
from .inverse import recover
from .predict import CHECKPOINT, load_checkpoint, reference_data


NOISE_MODELS = {
    "iid": "independent additive Gaussian per pixel and polarization in linear transmission",
    "gain": "multiplicative Gaussian gain shared by all TE and TM pixels of each grating",
}


def noise_pattern(scans, seed, mode):
    """Return a perturbation to multiply by sigma before adding it to each scan."""
    rng = np.random.default_rng(seed)
    if mode == "gain":
        # One draw per grating broadcasts across wavelength, angle, and both maps.
        gain = rng.standard_normal((len(scans["TE"]), 1, 1), dtype=np.float32)
        return {pol: values * gain for pol, values in scans.items()}
    return {pol: rng.standard_normal(scans[pol].shape, dtype=np.float32) for pol in ("TE", "TM")}


def summarize_conditions(conditions, test_count):
    """Summarize per-run metrics across noise seeds at each sigma."""
    by_sigma = {}
    for condition in conditions:
        if condition["sigma"] > 0:
            by_sigma.setdefault(condition["sigma"], []).append(condition)

    def mean_std(values):
        return {"mean": float(np.mean(values)), "std": float(np.std(values, ddof=1)) if len(values) > 1 else None}

    return [dict(
        sigma=sigma,
        seeds=[row["seed"] for row in rows],
        mean_absolute_error_nm={name: mean_std([row["mean_absolute_error_nm"][name] for row in rows])
                                for name in rows[0]["mean_absolute_error_nm"]},
        overall_mae_nm=mean_std([row["overall_mae_nm"] for row in rows]),
        all_three_within_pct={t: mean_std([100 * row["all_three_within_nm"][t] / test_count for row in rows])
                              for t in rows[0]["all_three_within_nm"]},
    ) for sigma, rows in sorted(by_sigma.items())]


def main():
    """Fit clean and noisy test scans while keeping the training references fixed."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--sigmas", type=float, nargs="+", default=[0.001, 0.005, 0.01],
                        help="Noise standard deviations in linear transmission units (iid) or relative gain (gain)")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0], help="Seeds for independent noise draws")
    parser.add_argument("--noise-mode", choices=NOISE_MODELS, default="iid", help="Measurement noise model")
    parser.add_argument("--clip", action="store_true", help="Clip noisy transmission values to [0, 1]")
    parser.add_argument("--limit", type=int, help="Use the first N held-out gratings for a quick check")
    parser.add_argument("--output", type=Path, default=RUNS / "noise_results.json")
    parser.add_argument("--resume", action="store_true", help="Reuse completed conditions in the output report")
    args = parser.parse_args()
    if any(not np.isfinite(sigma) or sigma <= 0 for sigma in args.sigmas):
        parser.error("--sigmas must contain positive, finite standard deviations")
    if any(seed < 0 for seed in args.seeds):
        parser.error("--seeds must contain nonnegative integers")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    model, state = load_checkpoint(args.checkpoint, args.device)
    split, geometry, maps = reference_data(args.data, state)
    train, test = split["train"], split["test"][:args.limit]
    library = {pol: values[train] for pol, values in maps.items()}
    clean = {pol: values[test] for pol, values in maps.items()}
    truth = geometry[test]
    report = {
        "epoch": state["epoch"],
        "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "device": args.device,
        "torch_version": str(torch.__version__),
        "numpy_version": np.__version__,
        "noise": NOISE_MODELS[args.noise_mode],
        "clip_to_unit_interval": args.clip,
        "test_gratings": len(test),
        "test_ids": test.tolist(),
        "true_geometry_nm": truth.tolist(),
        "conditions": [],
        "summary_by_sigma": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.resume:
        existing = json.loads(args.output.read_text(encoding="utf-8"))
        for key, value in report.items():
            if key not in ("conditions", "summary_by_sigma") and existing.get(key) != value:
                raise ValueError(f"Existing report has a different {key}")
        report["conditions"] = existing["conditions"]
    completed = {(row["sigma"], row["seed"]) for row in report["conditions"]}

    def save_report():
        """Update the seed summaries and replace the saved report after a complete write."""
        report["summary_by_sigma"] = summarize_conditions(report["conditions"], len(test))
        temp = args.output.with_suffix(args.output.suffix + ".tmp")
        temp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        temp.replace(args.output)

    def evaluate(scans, sigma, seed):
        """Fit and save one noise level and seed on the shared test split."""
        print(f"Evaluating sigma={sigma:g} seed={seed} on {len(test)} gratings", flush=True)
        prediction = recover(model, geometry[train], library, scans, args.device)
        scores = geometry_metrics(prediction, truth)
        scores["all_three_within_nm"] = {str(t): count for t, count in scores["all_three_within_nm"].items()}
        report["conditions"].append(dict(sigma=sigma, seed=seed, **scores, predictions_nm=prediction.tolist()))
        save_report()
        mae = ", ".join(f"{value:.3f}" for value in scores["mean_absolute_error_nm"].values())
        within = scores["all_three_within_nm"]["10"]
        print(f"sigma={sigma:g} seed={seed}: P, w, h MAE [{mae}] nm | within 10 nm: {within}/{len(test)}",
              flush=True)

    if (0.0, None) not in completed:
        evaluate(clean, sigma=0.0, seed=None)
    for seed in dict.fromkeys(args.seeds):
        pending = [sigma for sigma in dict.fromkeys(args.sigmas) if (sigma, seed) not in completed]
        if not pending:
            continue
        # Keep the noise pattern fixed across amplitudes to compare levels on the same perturbation.
        noise = noise_pattern(clean, seed, args.noise_mode)
        for sigma in pending:
            noisy = {pol: values + np.float32(sigma) * noise[pol] for pol, values in clean.items()}
            if args.clip:
                for values in noisy.values():
                    np.clip(values, 0.0, 1.0, out=values)
            evaluate(noisy, sigma, seed)
    save_report()
    for row in report["summary_by_sigma"]:
        if len(row["seeds"]) > 1:
            mae = row["overall_mae_nm"]
            within = row["all_three_within_pct"]["10"]
            print(f"sigma={row['sigma']:g}, {len(row['seeds'])} seeds: "
                  f"overall MAE {mae['mean']:.3f} +/- {mae['std']:.3f} nm | "
                  f"within 10 nm {within['mean']:.2f} +/- {within['std']:.2f}%")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
