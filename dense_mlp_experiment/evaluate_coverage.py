"""Fit Chip4 before and after a simulation-only fine-tune on the measurement grid."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch

import helpers
from .full_band import LAB_WAVELENGTHS, LAB_WINDOW, fit_pilot, forward_maps
from .full_band import load_processed_chip4, spectral_rmse, write_json
from .inverse import recover
from .model import ANGLES, WAVES, optical_grid
from .predict import CHECKPOINT, load_checkpoint, reference_data
from .prepare import ANGLES as MEASURED_ANGLES
from .prepare import POLS, load_scan, manifest
from .train import write_checkpoint


OVERLAP = (slice(int(np.searchsorted(LAB_WAVELENGTHS, WAVES[0])), None), slice(len(ANGLES)))
OVERLAP_WAVES = LAB_WAVELENGTHS[OVERLAP[0]]


def load_measurement_band(source, output, geometry, original):
    """Prepare paired simulations on the lab grid and verify their overlap with the original arrays."""
    shape = (len(geometry), len(LAB_WAVELENGTHS), len(MEASURED_ANGLES))
    maps = {}
    for pol in POLS:
        path = output / f"sim_{pol}.npy"
        with TemporaryDirectory(dir=output) as temporary:
            candidate = path
            if not path.exists():
                candidate = Path(temporary) / path.name
                scans = manifest(source / "aSiH" / pol)
                values = np.lib.format.open_memmap(candidate, mode="w+", dtype="<f4", shape=shape)
                for row, dimensions in enumerate(geometry):
                    values[row] = load_scan(scans[tuple(dimensions)], pol, dimensions,
                                            wavelength_slice=LAB_WINDOW[0], angle_slice=slice(None))
                    if (row + 1) % 1000 == 0:
                        print(f"Prepared {pol}: {row + 1}/{len(geometry)}", flush=True)
                values.flush()
                del values

            values = np.load(candidate, mmap_mode="r", allow_pickle=False)
            if values.shape != shape or values.dtype != np.float32:
                raise ValueError(f"Unexpected measurement-grid simulation layout in {candidate}")
            for first in range(0, len(geometry), 128):
                rows = slice(first, first + 128)
                np.testing.assert_array_equal(values[rows, *OVERLAP], original[pol][rows, :len(OVERLAP_WAVES)])
            del values
            if candidate != path:
                candidate.replace(path)
        maps[pol] = np.load(path, mmap_mode="r", allow_pickle=False)
    return maps


def fit_chip4(model, geometry, train, maps, measurements, wavelengths, angles, device):
    """Fit the two processed Chip4 maps and record the grid and spectral residuals."""
    reference = {pol: maps[pol][train] for pol in POLS}
    observed, valid, metadata = load_processed_chip4(measurements, wavelengths, angles, reference)
    estimate = recover(model, geometry[train], reference, observed, device, wavelengths=wavelengths, angles=angles)
    coords = optical_grid(SimpleNamespace(wavelengths=wavelengths, angles=angles), device)
    predicted = forward_maps(model, estimate, coords, (len(wavelengths), len(angles)), device)
    return dict(**metadata, predicted_geometry_nm=estimate[0].tolist(),
                spectral_rmse=spectral_rmse(predicted, observed, valid))


def main():
    """Compare the old wavelength overlap with wider inference windows on Chip4."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--source", type=Path, default=Path("raw_gratings"))
    parser.add_argument("--output", type=Path, default=Path("runs/dense_mlp_coverage"))
    parser.add_argument("--processed-measurements", type=Path, default=helpers.ROOT / "measured_data")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--steps", type=int, default=16000)
    parser.add_argument("--baseline-only", action="store_true", help="Fit the archived checkpoint on the overlap")
    args = parser.parse_args()
    if args.steps < 1 or args.threads < 1:
        parser.error("--steps and --threads must be positive")

    model, state = load_checkpoint(CHECKPOINT, args.device)
    torch.set_num_threads(args.threads)
    split, geometry, original = reference_data(args.data, state)
    train = split["train"]
    args.output.mkdir(parents=True, exist_ok=True)
    report_path = args.output / "coverage.json"
    overlap_maps = {pol: scans[:, :len(OVERLAP_WAVES)] for pol, scans in original.items()}
    report = {"archived_overlap": fit_chip4(model, geometry, train, overlap_maps, args.processed_measurements,
                                             OVERLAP_WAVES, ANGLES, args.device)}
    write_json(report_path, report)
    print(f"Archived overlap: {report['archived_overlap']['predicted_geometry_nm']} nm", flush=True)
    if args.baseline_only:
        return

    maps = load_measurement_band(args.source, args.output, geometry, original)
    config = dict(device=args.device, steps=args.steps, sample_seed=104, batch_size=1024)
    history, step, val = fit_pilot(model, maps, geometry, split, config, wavelengths=LAB_WAVELENGTHS,
                                   angles=MEASURED_ANGLES, validation_window=OVERLAP)
    write_checkpoint(args.output / "matched_pilot.pt", dict(
        weights=model.state_dict(), epoch=state["epoch"], finetune_steps=step, validation=history,
        selection_val_ids=val.tolist(), wavelengths_nm=LAB_WAVELENGTHS.tolist(), angles_deg=MEASURED_ANGLES.tolist(),
        **{key + "_ids": state[key + "_ids"] for key in split},
    ))
    windows = {
        "finetuned_overlap": OVERLAP,
        "finetuned_wavelength_extension": (slice(None), OVERLAP[1]),
        "finetuned_angle_extension": (OVERLAP[0], slice(None)),
        "finetuned_full": (slice(None), slice(None)),
    }
    for title, (wave_window, angle_window) in windows.items():
        references = {pol: scans[:, wave_window, angle_window] for pol, scans in maps.items()}
        report[title] = fit_chip4(model, geometry, train, references, args.processed_measurements,
                                  LAB_WAVELENGTHS[wave_window], MEASURED_ANGLES[angle_window], args.device)
        write_json(report_path, report)
        print(f"{title}: {report[title]['predicted_geometry_nm']} nm", flush=True)


if __name__ == "__main__":
    main()
