"""Measure geometry recovery on increasingly sparse wavelength or angle grids."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from . import DATA, RUNS
from .evaluate import geometry_metrics
from .inverse import recover
from .model import ANGLES, WAVES
from .predict import CHECKPOINT, DIMS, load_checkpoint, reference_data


WAVELENGTH_STEPS = (2, 4, 8)
ANGLE_STEPS = (1, 2, 5)
FIXED_WAVELENGTH_STEPS = (40, 8, 24)  # Candidate library, ranking, refinement, in nm.
FIXED_ANGLE_STEP = 10  # Degrees. All three angle grids contain these points.


def main():
    """Compare geometry recovery as wavelength or angle sample spacing increases."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--threads", type=int, default=2, help="PyTorch CPU threads")
    sweep = parser.add_mutually_exclusive_group()
    sweep.add_argument("--wavelength-steps", type=int, choices=WAVELENGTH_STEPS, nargs="+",
                       help="Wavelength sampling intervals in nm (default: 2 4 8)")
    sweep.add_argument("--angle-steps", type=int, choices=ANGLE_STEPS, nargs="+",
                       help="Incidence-angle sampling intervals in degrees")
    parser.add_argument("--limit", type=int, help="Use the first N held-out gratings for a quick check")
    parser.add_argument("--output", type=Path, help="JSON results path")
    parser.add_argument("--resume", action="store_true", help="Reuse matching completed conditions")
    args = parser.parse_args()
    if args.threads < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--threads and --limit must be positive")
    angle_sweep = args.angle_steps is not None
    steps = args.angle_steps if angle_sweep else args.wavelength_steps or WAVELENGTH_STEPS
    interval_key, coordinates_key, unit = ("angle_step_deg", "angles_deg", "deg") if angle_sweep else (
        "wavelength_step_nm", "wavelengths_nm", "nm")
    if args.output is None:
        args.output = RUNS / ("angle_resolution_results.json" if angle_sweep else "resolution_results.json")

    model, state = load_checkpoint(args.checkpoint, args.device)
    torch.set_num_threads(args.threads)
    split, geometry, scans = reference_data(args.data, state)
    train, test = split["train"], split["test"][:args.limit]
    truth = geometry[test]
    report = {
        "epoch": state["epoch"],
        "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "device": args.device,
        "threads": args.threads,
        "torch_version": str(torch.__version__),
        "numpy_version": np.__version__,
        "fixed_solver_wavelength_steps_nm": dict(zip(("library", "ranking", "refinement"), FIXED_WAVELENGTH_STEPS)),
        "test_gratings": len(test),
        "test_ids": test.tolist(),
        "true_geometry_nm": truth.tolist(),
        "conditions": [],
    }
    if angle_sweep:
        report.update(wavelengths_nm=WAVES.tolist(), fixed_solver_angle_step_deg=FIXED_ANGLE_STEP)
    else:
        report["angles_deg"] = ANGLES.tolist()
    if args.resume:
        saved = json.loads(args.output.read_text(encoding="utf-8"))
        if any(saved.get(key) != value for key, value in report.items() if key != "conditions"):
            raise ValueError("Saved report uses a different model, solver grid, test order or runtime")
        report["conditions"] = saved["conditions"]
    completed = {row[interval_key] for row in report["conditions"]}
    args.output.parent.mkdir(parents=True, exist_ok=True)

    for step in dict.fromkeys(steps):
        if step in completed:
            continue
        wave_step = int(WAVES[1] - WAVES[0]) if angle_sweep else step
        wave_slice = slice(None, None, wave_step // int(WAVES[1] - WAVES[0]))
        angle_slice = slice(None, None, step // int(ANGLES[1] - ANGLES[0])) if angle_sweep else slice(None)
        wavelengths, angles = WAVES[wave_slice], ANGLES[angle_slice]
        coordinates = angles if angle_sweep else wavelengths
        # Convert fixed physical search spacings into strides on the current grid.
        wave_strides = tuple(stage_step // wave_step for stage_step in FIXED_WAVELENGTH_STEPS)
        angle_strides = (FIXED_ANGLE_STEP // step,) * 3 if angle_sweep else (6, 2, 4)
        # The reference library and the query scans must use the same optical points.
        library = {pol: values[train, wave_slice, angle_slice] for pol, values in scans.items()}
        measured = {pol: values[test, wave_slice, angle_slice] for pol, values in scans.items()}
        print(f"Evaluating {step} {unit} spacing ({len(coordinates)} samples) on {len(test)} gratings", flush=True)
        prediction = recover(model, geometry[train], library, measured, args.device, wavelengths=wavelengths,
                             angles=angles, wavelength_strides=wave_strides, angle_strides=angle_strides)
        metrics = geometry_metrics(prediction, truth)
        error = prediction.astype(np.float64) - truth
        report["conditions"].append(dict(
            optical_values_per_grating=2 * len(wavelengths) * len(angles),
            **metrics, mean_signed_error_nm=dict(zip(DIMS, error.mean(axis=0).tolist(), strict=True)),
            p90_absolute_error_nm=dict(zip(DIMS, np.percentile(np.abs(error), 90, axis=0).tolist(), strict=True)),
            predictions_nm=prediction.tolist(), **{interval_key: step, coordinates_key: coordinates.tolist()},
        ))
        temp = args.output.with_suffix(args.output.suffix + ".tmp")
        temp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        temp.replace(args.output)
        mae = ", ".join(f"{value:.3f}" for value in metrics["mean_absolute_error_nm"].values())
        print(f"{step} {unit}: P, w, h MAE [{mae}] nm | within 10 nm: "
              f"{metrics['all_three_within_nm'][10]}/{len(test)}", flush=True)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
