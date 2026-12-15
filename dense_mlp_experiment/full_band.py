"""Train and compare MLP checkpoints over 500–1700 nm and 0–50 degrees."""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import helpers
from . import ARTIFACTS
from .evaluate import geometry_metrics
from .inverse import recover
from .model import ANGLES, WAVES, build, encode_geometry, optical_grid
from .predict import CHECKPOINT, load_checkpoint, reference_data
from .prepare import POLS, REVISION, WAVELENGTHS, load_scan, manifest
from .train import EPOCHS, train, write_checkpoint


DEFAULT_OUTPUT = Path("runs/lab_chip4/full_band_results")
FULL_BAND_CHECKPOINT = ARTIFACTS / "full_band_best.pt"
LAB_WINDOW = (slice(50, 351), slice(None))
LAB_WAVELENGTHS = np.arange(600, 1201, 2)
NATIVE_WINDOW = slice(250, 551)
PILOTS = ("warm_start", "scratch_pilot")
MODES = (*PILOTS, "scratch_100_epochs")


def digest(path):
    """Hash a file without reading the entire file into memory."""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_json(path, data):
    """Replace a saved report after the new file has been written."""
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def prepare(source, output, geometry, original):
    """Extract full wavelength maps and check alignment with the archived arrays."""
    output.mkdir(parents=True, exist_ok=True)
    shape = (len(geometry), len(WAVELENGTHS), len(ANGLES))
    np.save(output / "geometry.npy", geometry, allow_pickle=False)
    for pol in POLS:
        path = output / f"{pol}.npy"
        if not path.exists():
            scans = manifest(source / "aSiH" / pol)
            temporary = path.with_suffix(".tmp")
            values = np.lib.format.open_memmap(temporary, mode="w+", dtype="<f4", shape=shape)
            for i, dims in enumerate(geometry):
                values[i] = load_scan(scans[tuple(dims)], pol, dims, wavelength_slice=slice(None))
                if (i + 1) % 1000 == 0:
                    print(f"Prepared {pol}: {i + 1}/{len(geometry)}", flush=True)
            values.flush()
            del values
            temporary.replace(path)
        values = np.load(path, mmap_mode="r", allow_pickle=False)
        if values.shape != shape or values.dtype != np.float32:
            raise ValueError(f"Unexpected cache layout for {path}")
        for start in range(0, len(values), 128):
            rows = slice(start, start + 128)
            np.testing.assert_array_equal(values[rows, NATIVE_WINDOW], original[pol][rows])
    metadata = dict(dataset_revision=REVISION, wavelengths_nm=WAVELENGTHS.tolist(), angles_deg=ANGLES.tolist(),
                    files_sha256={p: digest(output / f"{p}.npy") for p in POLS})
    manifest_path = output / "metadata.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text(encoding="utf-8")) != metadata:
        raise ValueError(f"Prepared maps differ from the saved data fingerprints in {manifest_path}")
    write_json(manifest_path, metadata)
    print(f"Prepared full-band arrays in {output}", flush=True)


@torch.inference_mode()
def forward_maps(model, geometry, coords, grid_shape, device):
    """Reconstruct paired transmission maps from dimensions in nm."""
    units = encode_geometry(torch.as_tensor(geometry, dtype=torch.float32, device=device))
    spectra = []
    for row in units:
        spectra.append(torch.cat([model(row.expand(len(c), 3), c).cpu() for c in coords.split(16384)]))
    maps = torch.stack(spectra).numpy().reshape(len(units), *grid_shape, len(POLS))
    return {pol: maps[..., i] for i, pol in enumerate(POLS)}


def spectral_rmse(predicted, measured, valid=None):
    """Compute optical RMSE in linear transmission for each polarization."""
    residuals = {pol: predicted[pol] - measured[pol] for pol in POLS}
    if valid is not None:
        residuals = {pol: residuals[pol][valid[pol]] for pol in POLS}
    return {pol: float(np.sqrt(np.mean(residuals[pol]**2))) for pol in POLS}


def fit_pilot(model, maps, geometry, split, config, *, wavelengths=WAVELENGTHS, angles=ANGLES,
              validation_window=LAB_WINDOW):
    """Run the short budget with fixed draws and select on full-grid validation MSE."""
    device = config["device"]
    steps = config["steps"]
    model.train().requires_grad_(True)
    rng = np.random.default_rng(config["sample_seed"])
    units = encode_geometry(torch.as_tensor(geometry, dtype=torch.float32, device=device))
    coords = optical_grid(SimpleNamespace(wavelengths=wavelengths, angles=angles), device)
    shape = (len(wavelengths), len(angles))
    validation_ids = split["val"][:64]
    truth = {pol: scans[validation_ids] for pol, scans in maps.items()}
    lab_truth = {pol: scans[:, *validation_window] for pol, scans in truth.items()}
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=0.0001)
    history = []
    best_mse, best_step, best_weights = float("inf"), 0, None

    def validate(step):
        nonlocal best_mse, best_step, best_weights
        predicted = forward_maps(model, geometry[validation_ids], coords, shape, device)
        rmse = spectral_rmse(predicted, truth)
        lab_rmse = spectral_rmse({p: a[:, *validation_window] for p, a in predicted.items()}, lab_truth)
        mse = sum(value**2 for value in rmse.values()) / len(POLS)
        if not np.isfinite(mse):
            raise FloatingPointError(f"Nonfinite validation loss at step {step}")
        history.append(dict(step=step, validation_rmse=rmse, overlap_validation_rmse=lab_rmse))
        if mse < best_mse:
            best_mse, best_step = mse, step
            best_weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"Step {step}/{steps}: validation RMSE {rmse}, lab window {lab_rmse}", flush=True)

    validate(0)
    for step in range(1, steps + 1):
        # Recreate this generator for each run so the two initializations see the same points.
        gratings = rng.choice(split["train"], size=config["batch_size"])
        optics = rng.integers(len(coords), size=config["batch_size"])
        wave_index, angle_index = np.divmod(optics, len(angles))
        expected = np.stack([maps[pol][gratings, wave_index, angle_index] for pol in POLS], axis=-1)
        predicted = model(units[gratings], coords[optics])
        loss = (predicted - torch.as_tensor(expected, device=device)).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()
        if step % 2000 == 0 or step == steps:
            validate(step)
    model.load_state_dict(best_weights)
    return history, best_step, validation_ids


def model_path(folder, mode):
    """Resolve local checkpoints and use the packaged full-band model for a fresh evaluation."""
    if mode != "scratch_100_epochs":
        return folder / f"{mode}.pt"

    checkpoints = folder / mode / "checkpoints"
    best = checkpoints / "best.pt"
    final = checkpoints / f"epoch_{EPOCHS:03d}.pt"
    if not any(path.exists() for path in (best, final, checkpoints / "last.pt")):
        return FULL_BAND_CHECKPOINT
    if not final.is_file():
        raise ValueError("The local full-band training run must finish before evaluation")
    return best


def run_pilots(args, folder, maps, geometry, split, archive, dataset_meta):
    """Compare the two initializations using the same short training schedule."""
    config = dict(steps=args.steps, batch_size=1024, sample_seed=104, init_seed=42, threads=args.threads,
                  device=args.device, torch_version=str(torch.__version__), numpy_version=np.__version__,
                  original_sha256=digest(CHECKPOINT), prepared_data=dataset_meta)
    for mode in PILOTS:
        path = model_path(folder, mode)
        if path.exists():
            saved = torch.load(path, map_location="cpu", weights_only=True)
            if saved["pilot_config"] != config:
                raise ValueError(f"Pilot settings changed for {path}")
            print(f"Using existing {mode}: selected step {saved['finetune_steps']}", flush=True)
            continue
        torch.manual_seed(config["init_seed"])
        model = build().to(args.device)
        if mode == "warm_start":
            model.load_state_dict(archive["weights"])
        print(f"Training {mode} on {args.device}", flush=True)
        history, best_step, val = fit_pilot(model, maps, geometry, split, config)
        write_checkpoint(path, dict(weights=model.state_dict(), epoch=archive["epoch"] if mode == "warm_start" else 0,
                                    finetune_steps=best_step, pilot_config=config, validation=history,
                                    selection_val_ids=val.tolist(), **{k + "_ids": archive[k + "_ids"] for k in split}))
        write_json(folder / f"{mode}_validation.json", dict(config=config, selected_step=best_step, validation=history))


def load_processed_chip4(folder, wavelengths, angles, reference):
    """Load the repository scans and fill unusable pixels with the training mean."""
    observed = helpers.load_measurement(wavelengths, angles, folder=folder)
    largest = 1.6  # The same upper cutoff used by the direct models.
    valid = np.isfinite(observed) & (observed <= largest)
    if not valid.any(axis=(1, 2)).all():
        raise ValueError("Processed Chip4 scans must contain usable TE and TM measurements on the fit grid")
    fill = np.stack([reference[pol].mean(axis=0) for pol in POLS])
    filled, replaced = helpers.fill_missing(observed, fill, largest=largest)
    metadata = dict(processed_maps_sha256=hashlib.sha256(observed.tobytes()).hexdigest(),
                    wavelengths_nm=wavelengths.tolist(), angles_deg=angles.tolist(),
                    filled_pixel_fraction=replaced)
    return ({pol: filled[i:i + 1] for i, pol in enumerate(POLS)},
            {pol: valid[i:i + 1] for i, pol in enumerate(POLS)}, metadata)


def evaluate(args, folder, maps, geometry, split, dataset_meta):
    """Score both simulation grids and optionally score the real chip4 pair."""
    lab_sim = {p: a[:, *LAB_WINDOW] for p, a in maps.items()}
    train_ids, test_ids = split["train"], split["test"]
    truth = geometry[test_ids]
    measured, valid = None, None
    report_path = folder / "comparison.json"
    if args.processed_measurements is not None:
        # Use the direct models' sampling steps within the forward MLP's trained angular range.
        chip_waves, chip_angles = LAB_WAVELENGTHS[::2], ANGLES[::2]
        chip_reference = {p: a[train_ids, ::2, ::2] for p, a in lab_sim.items()}
        measured, valid, lab_meta = load_processed_chip4(args.processed_measurements, chip_waves, chip_angles,
                                                        chip_reference)
        lab_meta["nominal_chip4_nm"] = args.nominal
        report_path = folder / "comparison_processed_chip4.json"

    report = dict(test_ids=test_ids.tolist(), true_geometry_nm=truth.tolist(),
                  split_sizes={k: len(v) for k, v in split.items()}, device=args.device, threads=args.threads,
                  torch_version=str(torch.__version__), numpy_version=np.__version__, prepared_data=dataset_meta)
    if report_path.exists():
        previous = json.loads(report_path.read_text(encoding="utf-8"))
        if any(previous.get(k) != v for k, v in report.items()):
            raise ValueError("Saved benchmark uses a different runtime or data")
        report = previous
    else:
        report["conditions"] = {}
    if measured is not None:
        if any(k in report and report[k] != v for k, v in lab_meta.items()):
            raise ValueError("Saved benchmark uses a different chip4 input, grid or nominal geometry")
        report.update(lab_meta)

    for mode in args.models:
        path = model_path(folder, mode)
        print(f"{mode} checkpoint: {path}", flush=True)
        model, state = load_checkpoint(path, args.device)
        torch.set_num_threads(args.threads)
        for key, ids in split.items():
            np.testing.assert_array_equal(state[key + "_ids"], ids)
        fingerprint = digest(path)
        entry = report["conditions"].setdefault(mode, dict(checkpoint_sha256=fingerprint, selected_epoch=state["epoch"],
                                                           selected_pilot_steps=state.get("finetune_steps")))
        if entry["checkpoint_sha256"] != fingerprint:
            raise ValueError(f"Checkpoint changed since the previous evaluation: {path}")
        if measured is not None and "chip4" not in entry:
            pred = recover(model, geometry[train_ids], chip_reference, measured,
                           args.device, wavelengths=chip_waves, angles=chip_angles)
            coords = optical_grid(SimpleNamespace(wavelengths=chip_waves, angles=chip_angles), args.device)
            spectral = forward_maps(model, pred, coords, (len(chip_waves), len(chip_angles)), args.device)
            error = np.abs(pred[0] - args.nominal)
            entry["chip4"] = dict(predicted_geometry_nm=pred[0].tolist(), absolute_difference_nm=error.tolist(),
                                  mean_absolute_difference_nm=float(error.mean()),
                                  spectral_rmse=spectral_rmse(spectral, measured, valid))
            write_json(report_path, report)
        if measured is not None:
            print(f"{mode} on chip4: {entry['chip4']}", flush=True)
        if args.chip_only:
            continue
        for region, waves, sim in (("test_lab_grid", LAB_WAVELENGTHS, lab_sim), ("test_full_grid", WAVELENGTHS, maps)):
            if region not in entry:
                print(f"Evaluating {mode}, {region}, {len(test_ids)} gratings", flush=True)
                predictions = recover(model, geometry[train_ids], {p: a[train_ids] for p, a in sim.items()},
                                      {p: a[test_ids] for p, a in sim.items()}, args.device, wavelengths=waves, angles=ANGLES)
                errors = np.abs(predictions.astype(np.float64) - truth)
                entry[region] = dict(**geometry_metrics(predictions, truth),
                                     p90_absolute_error_nm=np.percentile(errors, 90, axis=0).tolist(),
                                     predictions_nm=predictions.tolist())
                write_json(report_path, report)
            scores = entry[region]
            counts = scores["all_three_within_nm"]
            within = counts.get("10", counts.get(10))
            print(f"{mode} {region}: {scores['overall_mae_nm']:.3f} nm MAE, "
                  f"{within}/{len(test_ids)} within 10 nm", flush=True)
    print(f"Results in {report_path}")


def main():
    """Prepare, train, or evaluate the full-band experiment."""
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("prepare", "pilot", "scratch", "evaluate"))
    cli.add_argument("--data", type=Path, default=Path("data"))
    cli.add_argument("--source", type=Path, default=Path("raw_gratings"))
    cli.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cpu", help="Device for pilots and evaluation")
    cli.add_argument("--threads", type=int, default=4, help="CPU threads for pilots and evaluation")
    cli.add_argument("--steps", type=int, default=16000, help="Optimizer updates per short pilot")
    cli.add_argument("--processed-measurements", type=Path, help="Chip4 folder with TE and TM subfolders")
    cli.add_argument("--nominal", nargs=3, type=float, default=[300, 185, 465], metavar=("P_NM", "W_NM", "H_NM"))
    cli.add_argument("--models", nargs="+", choices=MODES, default=list(MODES))
    cli.add_argument("--chip-only", action="store_true")
    args = cli.parse_args()
    if args.steps < 1 or args.threads < 1:
        cli.error("--steps and --threads must be positive")
    if args.chip_only and args.processed_measurements is None:
        cli.error("--chip-only requires --processed-measurements")
    if not (np.array_equal(WAVELENGTHS[LAB_WINDOW[0]], LAB_WAVELENGTHS)
            and np.array_equal(WAVELENGTHS[NATIVE_WINDOW], WAVES)):
        raise ValueError("Prepared spectral slices do not match the laboratory and original grids")

    folder = args.output
    prepared = folder / "data"
    _, state = load_checkpoint(CHECKPOINT, "cpu")
    torch.set_num_threads(args.threads)
    split, geometry, original = reference_data(args.data, state)
    if args.phase == "prepare":
        prepare(args.source, prepared, geometry, original)
        return
    metadata = json.loads((prepared / "metadata.json").read_text(encoding="utf-8"))
    if (metadata.get("dataset_revision") != REVISION or metadata.get("wavelengths_nm") != WAVELENGTHS.tolist()
            or metadata.get("angles_deg") != ANGLES.tolist()):
        raise ValueError("Prepared data has a different dataset revision or optical grid")
    for pol in POLS:
        if digest(prepared / f"{pol}.npy") != metadata["files_sha256"][pol]:
            raise ValueError(f"Prepared {pol} data differs from the archived fingerprint")
    if args.phase == "scratch":
        train(prepared, folder / "scratch_100_epochs", wavelengths=WAVELENGTHS, shuffle_on_cpu=True)
        return
    maps = {p: np.load(prepared / f"{p}.npy", mmap_mode="r", allow_pickle=False) for p in POLS}
    if args.phase == "pilot":
        run_pilots(args, folder, maps, geometry, split, state, metadata)
    else:
        evaluate(args, folder, maps, geometry, split, metadata)


if __name__ == "__main__":
    main()
