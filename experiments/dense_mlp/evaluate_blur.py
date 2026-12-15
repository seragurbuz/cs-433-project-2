"""Evaluate geometry recovery under wavelength blur of held-out TE/TM scans."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from . import DATA, RUNS, SOURCE
from .evaluate import geometry_metrics
from .inverse import recover
from .model import ANGLES, WAVES
from .predict import CHECKPOINT, DIMS, load_checkpoint, reference_data
from .prepare import WAVELENGTHS, load_scan, manifest


DEFAULT_FWHMS = (0, 2, 4, 8, 16)
WAVE_STEP_NM = int(WAVES[1] - WAVES[0])
FWHM_TO_SIGMA = 1 / (2 * np.sqrt(2 * np.log(2)))
TRUNCATE = 4
# Even the widest Gaussian must use real scan points at the edges of the output window.
MARGIN = int(TRUNCATE * max(DEFAULT_FWHMS) * FWHM_TO_SIGMA / WAVE_STEP_NM + 0.5)


def blur_wavelength(scan, fwhm_nm):
    """Blur linear transmission along wavelength in [gratings, wavelengths, angles].

    The input includes MARGIN samples on both wavelength ends. The output contains
    only the center window, with angle sampling unchanged.
    """
    center = scan[:, MARGIN:-MARGIN, :]
    sigma = fwhm_nm * FWHM_TO_SIGMA / WAVE_STEP_NM
    radius = int(TRUNCATE * sigma + 0.5)
    if radius == 0:
        return center
    offsets = np.arange(-radius, radius + 1)
    weights = np.exp(-0.5 * (offsets / sigma) ** 2)
    weights /= weights.sum()
    blurred = np.zeros(center.shape, dtype=np.float64)
    for offset, weight in zip(offsets, weights, strict=True):
        start = MARGIN + offset
        blurred += weight * scan[:, start:start + center.shape[1], :]
    return blurred.astype(scan.dtype)


def read_test_scans(source, maps, test, truth):
    """Load native test scans with margins and verify the center against prepared data."""
    first = np.searchsorted(WAVELENGTHS, WAVES[0]) - MARGIN
    wavelength_slice = slice(first, first + len(WAVES) + 2 * MARGIN)
    scans = {}
    for pol, prepared in maps.items():
        paths = manifest(source / "aSiH" / pol)
        scans[pol] = np.stack([load_scan(paths[tuple(shape)], pol, shape, wavelength_slice=wavelength_slice)
                               for shape in truth])
        np.testing.assert_array_equal(blur_wavelength(scans[pol], 0), prepared[test])
    return scans


def paired_changes(delta, truth):
    """Summarize changes in absolute error by thirds of each true dimension."""
    groups = {}
    for axis, dim in enumerate(DIMS):
        order = np.argsort(truth[:, axis], kind="stable")
        groups[dim] = []
        for label, rows in zip(("lower", "middle", "upper"), np.array_split(order, 3), strict=True):
            if len(rows):
                groups[dim].append(dict(
                    group=label, gratings=len(rows), true_range_nm=truth[rows[[0, -1]], axis].tolist(),
                    mean_delta_absolute_error_nm=dict(zip(DIMS, delta[rows].mean(axis=0).tolist(), strict=True)),
                ))
    return groups


def main():
    """Compare clean and blurred test scans at the same wavelength and angle samples."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE, help="Downloaded release containing aSiH/TE and aSiH/TM")
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--threads", type=int, default=2, help="PyTorch CPU threads")
    parser.add_argument("--fwhms", type=float, nargs="+", default=DEFAULT_FWHMS,
                        help="Gaussian full widths at half maximum in nm (default: 0 2 4 8 16)")
    parser.add_argument("--limit", type=int, help="Use the first N held-out gratings for a quick check")
    parser.add_argument("--output", type=Path, default=RUNS / "wavelength_blur_results.json")
    parser.add_argument("--resume", action="store_true", help="Reuse matching completed conditions")
    args = parser.parse_args()
    if args.threads < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--threads and --limit must be positive")
    if any(not 0 <= width <= max(DEFAULT_FWHMS) for width in args.fwhms):
        parser.error("--fwhms must contain finite widths between 0 and 16 nm")

    model, state = load_checkpoint(args.checkpoint, args.device)
    torch.set_num_threads(args.threads)
    split, geometry, maps = reference_data(args.data, state)
    train, test = split["train"], split["test"][:args.limit]
    truth = geometry[test]
    print(f"Reading native wavelength margins for {len(test)} held-out gratings", flush=True)
    scans = read_test_scans(args.source, maps, test, truth)
    library = {pol: scan[train] for pol, scan in maps.items()}
    report = {
        "epoch": state["epoch"],
        "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "device": args.device,
        "threads": args.threads,
        "torch_version": str(torch.__version__),
        "numpy_version": np.__version__,
        "wavelengths_nm": WAVES.tolist(),
        "angles_deg": ANGLES.tolist(),
        "blur_model": "Gaussian along wavelength in linear transmission, applied only to test scans",
        "truncate_sigma": TRUNCATE,
        "native_margin_samples": MARGIN,
        "native_test_scan_sha256": {pol: hashlib.sha256(scan).hexdigest() for pol, scan in scans.items()},
        "test_gratings": len(test),
        "test_ids": test.tolist(),
        "true_geometry_nm": truth.tolist(),
        "conditions": [],
    }
    if args.resume:
        saved = json.loads(args.output.read_text(encoding="utf-8"))
        if any(saved.get(key) != value for key, value in report.items() if key != "conditions"):
            raise ValueError("Saved report uses a different model, grid, scans, test order or runtime")
        report["conditions"] = saved["conditions"]
    finished = {row["fwhm_nm"]: row for row in report["conditions"]}
    args.output.parent.mkdir(parents=True, exist_ok=True)

    for fwhm in dict.fromkeys((0, *args.fwhms)):
        if fwhm in finished:
            continue
        print(f"Evaluating {fwhm:g} nm FWHM on {len(test)} gratings", flush=True)
        measured = {pol: blur_wavelength(scan, fwhm) for pol, scan in scans.items()}
        prediction = recover(model, geometry[train], library, measured, args.device)
        metrics = geometry_metrics(prediction, truth)
        error = prediction.astype(np.float64) - truth
        absolute = np.abs(error)
        # Positive deltas mean the fit got worse for that geometry and dimension.
        if fwhm == 0:
            delta = np.zeros_like(absolute)
        else:
            clean_error = np.asarray(finished[0]["predictions_nm"]) - truth
            delta = absolute - np.abs(clean_error)
        condition = dict(
            fwhm_nm=fwhm, sigma_nm=fwhm * FWHM_TO_SIGMA, **metrics,
            mean_signed_error_nm=dict(zip(DIMS, error.mean(axis=0).tolist(), strict=True)),
            p90_absolute_error_nm=dict(zip(DIMS, np.percentile(absolute, 90, axis=0).tolist(), strict=True)),
            mean_delta_absolute_error_nm=dict(zip(DIMS, delta.mean(axis=0).tolist(), strict=True)),
            delta_absolute_error_nm=delta.tolist(), paired_by_true_geometry=paired_changes(delta, truth),
            predictions_nm=prediction.tolist(),
        )
        finished[fwhm] = condition
        report["conditions"].append(condition)
        temp = args.output.with_suffix(args.output.suffix + ".tmp")
        temp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        temp.replace(args.output)
        mae = ", ".join(f"{value:.3f}" for value in metrics["mean_absolute_error_nm"].values())
        print(f"{fwhm:g} nm FWHM: P, w, h MAE [{mae}] nm | within 10 nm: "
              f"{metrics['all_three_within_nm'][10]}/{len(test)}", flush=True)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
