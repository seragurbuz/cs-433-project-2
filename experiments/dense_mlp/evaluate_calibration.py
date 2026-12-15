"""Stress-test geometry recovery with systematic wavelength and incidence-angle offsets."""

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


WAVE_STEP, ANGLE_STEP = int(WAVES[1] - WAVES[0]), int(ANGLES[1] - ANGLES[0])
# Leave one grid point at each edge for interpolation in either direction.
INNER_WAVES, INNER_ANGLES = WAVES[1:-1], ANGLES[1:-1]


def shifted_scan(scan, wavelength_nm, angle_deg):
    """Interpolate [gratings, wavelengths, angles] along one axis on the interior grid.

    A positive offset samples a higher wavelength or angle while keeping the nominal
    coordinate labels unchanged. Zero offsets return the clean interior slice.
    """
    center = scan[:, 1:-1, 1:-1]
    if wavelength_nm:
        neighbor = scan[:, 2:, 1:-1] if wavelength_nm > 0 else scan[:, :-2, 1:-1]
        fraction = np.float32(abs(wavelength_nm) / WAVE_STEP)
    elif angle_deg:
        neighbor = scan[:, 1:-1, 2:] if angle_deg > 0 else scan[:, 1:-1, :-2]
        fraction = np.float32(abs(angle_deg) / ANGLE_STEP)
    else:
        return center
    return (1 - fraction) * center + fraction * neighbor


def main():
    """Compare geometry recovery across one-axis calibration offsets."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--threads", type=int, default=2, help="PyTorch CPU threads")
    parser.add_argument("--wavelength-shifts", type=float, nargs="*", default=[-2, -0.5, 0.5, 2],
                        help="Signed wavelength offsets in nm, evaluated separately")
    parser.add_argument("--angle-shifts", type=float, nargs="*", default=[-0.5, -0.1, 0.1, 0.5],
                        help="Signed incidence-angle offsets in degrees, evaluated separately")
    parser.add_argument("--skip-clean", action="store_true", help="Omit the shared clean condition in this output")
    parser.add_argument("--limit", type=int, help="Use the first N held-out gratings for a quick check")
    parser.add_argument("--output", type=Path, default=RUNS / "calibration_results.json")
    parser.add_argument("--resume", action="store_true", help="Reuse matching completed conditions")
    args = parser.parse_args()
    if args.threads < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--threads and --limit must be positive")
    for shifts, step, option in ((args.wavelength_shifts, WAVE_STEP, "--wavelength-shifts"),
                                 (args.angle_shifts, ANGLE_STEP, "--angle-shifts")):
        if any(not np.isfinite(shift) or not 0 < abs(shift) <= step for shift in shifts):
            parser.error(f"{option} must contain nonzero finite offsets within one native grid step ({step})")
    conditions = [] if args.skip_clean else [(0.0, 0.0)]
    conditions += [(shift, 0.0) for shift in dict.fromkeys(args.wavelength_shifts)]
    conditions += [(0.0, shift) for shift in dict.fromkeys(args.angle_shifts)]
    if not conditions:
        parser.error("Select at least one condition")

    model, state = load_checkpoint(args.checkpoint, args.device)
    torch.set_num_threads(args.threads)
    split, geometry, scans = reference_data(args.data, state)
    train, test = split["train"], split["test"][:args.limit]
    truth = geometry[test]
    library = {pol: scan[train, 1:-1, 1:-1] for pol, scan in scans.items()}
    clean = {pol: scan[test] for pol, scan in scans.items()}
    report = {
        "epoch": state["epoch"],
        "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "device": args.device,
        "threads": args.threads,
        "torch_version": str(torch.__version__),
        "numpy_version": np.__version__,
        "wavelengths_nm": INNER_WAVES.tolist(),
        "angles_deg": INNER_ANGLES.tolist(),
        "shift_convention": "T_observed(lambda, theta) = T_clean(lambda + delta_lambda, theta + delta_theta)",
        "test_gratings": len(test),
        "test_ids": test.tolist(),
        "true_geometry_nm": truth.tolist(),
        "conditions": [],
    }
    if args.resume:
        saved = json.loads(args.output.read_text(encoding="utf-8"))
        if any(saved.get(key) != value for key, value in report.items() if key != "conditions"):
            raise ValueError("Saved report uses a different model, grid, test order or runtime")
        report["conditions"] = saved["conditions"]
    finished = {(row["wavelength_shift_nm"], row["angle_shift_deg"]) for row in report["conditions"]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for wavelength_shift, angle_shift in conditions:
        if (wavelength_shift, angle_shift) in finished:
            continue
        label = f"delta wavelength={wavelength_shift:+g} nm, delta angle={angle_shift:+g} deg"
        print(f"Evaluating {label} on {len(test)} gratings", flush=True)
        measured = {pol: shifted_scan(scan, wavelength_shift, angle_shift) for pol, scan in clean.items()}
        prediction = recover(model, geometry[train], library, measured, args.device,
                             wavelengths=INNER_WAVES, angles=INNER_ANGLES)
        metrics = geometry_metrics(prediction, truth)
        signed = (prediction.astype(np.float64) - truth).mean(axis=0)
        report["conditions"].append(dict(
            wavelength_shift_nm=wavelength_shift, angle_shift_deg=angle_shift, **metrics,
            mean_signed_error_nm=dict(zip(DIMS, signed.tolist(), strict=True)),
            predictions_nm=prediction.tolist(),
        ))
        temp = args.output.with_suffix(args.output.suffix + ".tmp")
        temp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        temp.replace(args.output)
        mae = ", ".join(f"{value:.3f}" for value in metrics["mean_absolute_error_nm"].values())
        within = metrics["all_three_within_nm"][10]
        print(f"{label}: P, w, h MAE [{mae}] nm | P bias {signed[0]:+.3f} nm | within 10 nm {within}/{len(test)}",
              flush=True)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
