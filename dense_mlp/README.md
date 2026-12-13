# Dense MLP for rectangular grating recovery

This folder contains the **final checkpoint from epoch 100**. Its 50,562-parameter network takes period, width as a fraction of period, height, wavelength and angle as inputs. Four dense layers of 128 SiLU units predict the zeroth-order transmitted fractions for TE and TM. To recover an unknown grating, the inverse solver tries candidate geometries, compares the predicted transmission with both scans, and refines the best fit.

The repository's direct MLP takes TE and TM maps as input. This module uses a forward MLP and fits the geometry by comparing its predicted maps with the input maps. The packaged checkpoint uses the original 1,000–1,600 nm grid. The Chip4 workflow below uses separate full-band weights.

## Quick start

Run the commands below from the repository root. The default `data/` and `runs/` paths are relative to that directory. The shipped checkpoint and split are resolved from `dense_mlp/artifacts/` inside the package.

| Goal | Inputs | Device |
|---|---|---|
| [Check the installation with one prediction](#run-the-checkpoint) | Shipped checkpoint | CPU or CUDA |
| [Recover a geometry or evaluate the checkpoint](#infer-dimensions-evaluate-or-retrain) | [Prepared data](#prepare-the-paired-scans) and the shipped checkpoint. A single-geometry fit also takes a native TE/TM scan pair. | CPU or CUDA |
| [Retrain the model](#infer-dimensions-evaluate-or-retrain) | Prepared data and the shipped split | CUDA |
| [Run the robustness experiments](#test-robustness-to-measurement-noise) | Prepared data and the shipped checkpoint. The blur experiment also reads native scans. | CPU or CUDA |
| [Reproduce the full-band and chip4 study](#full-band-training-and-chip4-evaluation) | Prepared data, native simulations and, for the real scan fit, `measured_data/` | CUDA training, CPU or CUDA evaluation |

## Run the checkpoint

The [repository requirements](../requirements.txt) include the dependencies for this module. The [archived versions](requirements.txt) document the training environment. The archived training run used Python 3.14.3, NumPy 2.4.2, and PyTorch `2.11.0+cu130`. The CPU robustness tables were generated separately with NumPy 2.5.5 and PyTorch `2.15.0+cpu`.

```sh
python -m pip install -r requirements.txt
python -m dense_mlp.predict --point 710 257 145 1300 20
```

The example predicts transmission at 1,300 nm and 20° for a grating with period 710 nm, width 257 nm and height 145 nm. It uses just the [shipped checkpoint](artifacts/epoch_100.pt). Expected transmitted fractions are approximately **0.4603 TE** and **0.9779 TM**.

## Prepare the paired scans

Inverse fitting, evaluation and training use the full 5,000-grating simulation release. Download the pinned revision and prepare it once. The first command installs the dataset download CLI.

```sh
python -m pip install huggingface_hub
hf download phdmustafayucel/rectangular_ridges --repo-type dataset --revision b97d341ca60ad8731686161b962da9525164ec69 --include "aSiH/T*/*" --local-dir raw_gratings
python -m dense_mlp.prepare --source raw_gratings --output data
```

Preparation checks grating identities and transmission array fingerprints, extracts wavelengths 1,000–1,600 nm and incidence angles 0–50°, and writes `geometry.npy`, `TE.npy` and `TM.npy`. Each polarization map has 301 wavelengths and 51 angles. [Pinned dataset](https://huggingface.co/datasets/phdmustafayucel/rectangular_ridges/tree/b97d341ca60ad8731686161b962da9525164ec69)

The downloaded TE and TM files take about 9.6 GiB on disk. The prepared arrays take about 586 MiB. The archived split refers to rows in the prepared order, which preserves the original 700 geometry rows first and sorts the remaining rows by period, width, and height.

## Infer dimensions, evaluate or retrain

Estimate period, width and height in nm from a pair of native TE and TM files for the same grating. The example uses a held-out geometry. The solver uses only training scans in its reference library.

```sh
python -m dense_mlp.predict --scans raw_gratings/aSiH/TE/aSiH_TE_g0154_P685_w216_h229.npz raw_gratings/aSiH/TM/aSiH_TM_g0154_P685_w216_h229.npz --data data
```

To evaluate the saved model on the original 500 test gratings, or train a fresh model on the original split, run the corresponding command.

```sh
python -m dense_mlp.evaluate --data data --output runs/test_predictions.csv
python -m dense_mlp.train --data data --output runs/dense_mlp
```

The split is by geometry, with 4,000 training gratings, 500 validation gratings and 500 test gratings. Each of the 100 epochs visits every training grating and optical coordinate once. The batch size is 3,072 paired transmission samples. AdamW minimizes the joint mean squared transmission error with a cosine learning-rate schedule from 0.0017 to 0.000102. Training uses seed `42` for model initialization and `433` for shuffling. The inverse solver uses seed `433` for the Sobol candidate library and `43` for coordinate sampling.

The trainer resumes from `checkpoints/last.pt` inside its output directory. Use a new `--output` directory for a fresh run. It writes `best.pt` when validation optical MSE improves and `epoch_100.pt` at the end. The published benchmark uses epoch 100. The lowest validation optical MSE in the archived history occurred at epoch 99.

The archived training loop took about 8 min 38 sec on an NVIDIA GeForce RTX 5070 Laptop GPU, excluding data preparation and evaluation. The float32 training and validation target tensors alone account for about 527 MiB of GPU memory. Total use also includes optimizer state, shuffle indices, and CUDA graph buffers. A full inverse evaluation fits 500 geometries and its runtime depends on the device.

## Held-out performance at epoch 100

| Result on 500 simulated gratings | Value |
|---|---:|
| All three dimensions within ±5 nm | 447/500 (89.4%) |
| All three dimensions within ±10 nm | 481/500 (96.2%) |
| All three dimensions within ±20 nm | 496/500 (99.2%) |
| Mean absolute error across all three dimensions | 1.47 nm |
| Period / width / height mean absolute errors | 2.34 / 0.86 / 1.20 nm |

This table reports the archived epoch-100 benchmark. The CPU robustness sections below report their own clean baselines on the same test geometries. The inverse search samples optical coordinates in batches, so fitting a single scan can give a slightly different estimate. The evaluation command preserves the archived test order.

## Shipped artifacts

| File | Origin and use |
|---|---|
| [split.npz](artifacts/split.npz) | Exact train, validation, and test row IDs from the original split. Training reuses them, and evaluation checks them against the IDs stored in the checkpoint. |
| [epoch_100.pt](artifacts/epoch_100.pt) | Final checkpoint from the archived training run. The training command writes a new checkpoint to `runs/dense_mlp/checkpoints/epoch_100.pt`. |
| [config.json](artifacts/config.json) and [history.csv](artifacts/history.csv) | Original training settings and per-epoch losses, learning rates, and elapsed times. The training command writes both files to its output directory. |
| [test_predictions.csv](artifacts/test_predictions.csv) | Archived predictions and optical errors for the 500 test geometries. The evaluation command writes geometry IDs, labels, and predictions to `runs/test_predictions.csv` for a new run. |
| [metrics.json](artifacts/metrics.json) | Published geometry metrics, optical metrics at true and fitted geometries, and the checkpoint SHA-256. The evaluation command recomputes the geometry metrics and prints them as JSON. |

## Code overview

| File | Role |
|---|---|
| [prepare.py](prepare.py) | Pairs native TE/TM scans, checks data fingerprints, and writes aligned arrays. |
| [model.py](model.py) | Defines the forward MLP, the optical grid, and the geometry transforms and bounds. |
| [train.py](train.py) | Trains the forward MLP, evaluates validation loss, and saves or resumes checkpoints. |
| [inverse.py](inverse.py) | Finds candidate geometries from training scans and Sobol samples, then refines them against the measured transmission. |
| [predict.py](predict.py) | Runs a forward prediction at one optical coordinate or an inverse fit from a scan pair. |
| [evaluate.py](evaluate.py) | Evaluates inverse recovery on the archived test split and exports geometry predictions. |
| [evaluate_noise.py](evaluate_noise.py), [evaluate_calibration.py](evaluate_calibration.py), [evaluate_resolution.py](evaluate_resolution.py), [evaluate_blur.py](evaluate_blur.py) | Run the noise, calibration, sampling-density, and spectral-blur sweeps. |
| [full_band.py](full_band.py) | Prepares the full wavelength grid, runs the training variants, and evaluates both simulated and real scans. |

## Test robustness to measurement noise

Run a clean baseline and three Gaussian noise levels on the same 500 test gratings.

```sh
python -m dense_mlp.evaluate_noise --data data --device cpu --sigmas 0.001 0.005 0.01
```

The standard deviations are in linear transmission units. For example, `0.01` means one percentage point. Noise is independent across pixels and polarizations. The checkpoint and training reference maps stay fixed. Within each seed, the script uses the same noise pattern at every level and scales its amplitude. By default the noisy values can extend outside `[0, 1]`. Use `--clip` to model a measurement pipeline that clips them.

Add `--seeds 0 1 2 3 4` to the command above to reproduce the CPU table with five independent noise draws per level on the same test split. The JSON report retains each run and summarizes each noise level with the mean and sample standard deviation of MAE and the joint success percentages. The standard deviation is `null` when there is only one draw.

```sh
python -m dense_mlp.evaluate_noise --data data --device cpu --sigmas 0.01 --seeds 0 1 2 3 4 --output runs/noise_iid_sigma01_five_seeds.json
```

Add `--clip` and use a different output path to evaluate the same draws with clipping. Use `--noise-mode gain` to simulate a relative calibration or source-gain error. Each grating receives one Gaussian multiplier shared by all wavelengths, angles, and both polarizations. In this mode, `--sigmas 0.01` means a 1% relative gain standard deviation.

For a quick check, use `--limit 5 --sigmas 0.01 --output runs/noise_smoke.json`. The full report defaults to `runs/noise_results.json` and includes per-grating predictions, per-parameter MAE, and joint tolerance counts. Use the same device for clean and noisy comparisons.

Add `--resume` to reuse completed conditions in a saved report. The script checks the checkpoint hash, device, library versions, noise settings, and test IDs before appending missing runs.

### CPU results

These runs used the published epoch-100 checkpoint, the same 500 archived test geometries, PyTorch `2.15.0+cpu`, and NumPy `2.5.5`. Independent additive Gaussian noise was applied without clipping. Each noisy row reports the mean and sample standard deviation across seeds 0-4 on the fixed test set.

| Noise standard deviation | Period MAE (nm) | Width MAE (nm) | Height MAE (nm) | Overall MAE (nm) | All three within 10 nm (%) |
|---:|---:|---:|---:|---:|---:|
| 0 (clean) | 2.231 | 0.751 | 1.246 | 1.409 | 95.60 |
| 0.001 | 2.179 ± 0.044 | 0.704 ± 0.020 | 1.176 ± 0.049 | 1.353 ± 0.033 | 96.28 ± 0.36 |
| 0.005 | 2.305 ± 0.110 | 0.775 ± 0.087 | 1.209 ± 0.065 | 1.430 ± 0.069 | 96.00 ± 0.55 |
| 0.010 | 2.294 ± 0.187 | 0.757 ± 0.104 | 1.176 ± 0.056 | 1.409 ± 0.097 | 96.12 ± 0.58 |

These results describe the specified additive noise model on one fixed test set.

### Scan-wide gain variation

```sh
python -m dense_mlp.evaluate_noise --data data --device cpu --noise-mode gain --sigmas 0.01 --seeds 0 1 2 3 4 --output runs/noise_gain_sigma01_five_seeds.json
python -m dense_mlp.evaluate_noise --data data --device cpu --noise-mode gain --sigmas 0.02 --seeds 0 1 2 3 4 --output runs/noise_gain_sigma02_five_seeds.json
```

The gain experiment uses the same 500 gratings and clean CPU reference. Each grating receives a common relative gain across its TE and TM scans. The 1% and 2% conditions use the same five noise seeds and scale each draw by the indicated standard deviation. Clipping is disabled for all conditions. The additive standard deviation is one percentage point of transmission. The gain standard deviation is relative to each transmission value.

| Condition | Period MAE (nm) | Width MAE (nm) | Height MAE (nm) | Overall MAE (nm) | All three within 5 nm (%) | All three within 10 nm (%) |
|---|---:|---:|---:|---:|---:|---:|
| Clean | 2.231 | 0.751 | 1.246 | 1.409 | 88.60 | 95.60 |
| Additive pixel noise, σ = 0.01 | 2.294 ± 0.187 | 0.757 ± 0.104 | 1.176 ± 0.056 | 1.409 ± 0.097 | 88.24 ± 0.86 | 96.12 ± 0.58 |
| Relative gain, σ = 1% | 3.070 ± 0.087 | 1.124 ± 0.080 | 1.916 ± 0.112 | 2.036 ± 0.083 | 81.32 ± 1.20 | 91.48 ± 1.01 |
| Relative gain, σ = 2% | 4.207 ± 0.137 | 1.735 ± 0.088 | 2.962 ± 0.166 | 2.968 ± 0.066 | 77.96 ± 0.38 | 86.72 ± 1.10 |

At 2% gain variation, overall MAE was about 46% higher than at 1% and about twice the clean value. Joint success within 10 nm fell by 4.76 percentage points from 1% to 2% gain.

## Test calibration offsets

```sh
python -m dense_mlp.evaluate_calibration --data data --device cpu --threads 4
```

The default sweep tests wavelength offsets of ±0.5 and ±2 nm and incidence-angle offsets of ±0.1 and ±0.5°, one axis at a time. Each condition applies the same offset to all held-out TE and TM scans while the solver receives nominal coordinates. The training reference maps stay clean. All conditions, including the clean baseline, use the same interior grid of 1,002–1,598 nm and 1–49°. This leaves room for linear interpolation without extrapolating beyond the measured grid.

`runs/calibration_results.json` records per-grating predictions, MAE, signed mean error, and joint tolerance counts. `--limit 5` runs a quick check. Use `--resume` with the same output file to retain completed conditions. Compare shifts against the clean baseline in this report, which uses the same cropped grid.

### Calibration results on CPU

Each condition used the same 500 held-out gratings and the archived epoch-100 checkpoint. The clean row uses the same interior grid as the shifted rows. Positive offsets sample transmission at higher physical wavelengths or angles and keep the nominal coordinates fixed.

| Wavelength offset (nm) | Angle offset (deg) | Period MAE (nm) | Width MAE (nm) | Height MAE (nm) | Period bias (nm) | All three within 5 nm | All three within 10 nm |
|---:|---:|---:|---:|---:|---:|---:|---:|
| +0 | +0 | 2.245 | 0.718 | 1.268 | -0.411 | 438/500 | 480/500 |
| -2 | +0 | 2.444 | 1.004 | 1.755 | +0.708 | 433/500 | 479/500 |
| -0.5 | +0 | 2.204 | 0.750 | 1.241 | -0.175 | 448/500 | 479/500 |
| +0.5 | +0 | 2.251 | 0.709 | 1.217 | -0.581 | 447/500 | 481/500 |
| +2 | +0 | 2.836 | 1.134 | 1.717 | -1.648 | 429/500 | 478/500 |
| +0 | -0.5 | 3.628 | 1.103 | 1.396 | -2.434 | 417/500 | 474/500 |
| +0 | -0.1 | 2.230 | 0.704 | 1.178 | -0.688 | 446/500 | 481/500 |
| +0 | +0.1 | 2.237 | 0.680 | 1.148 | +0.004 | 446/500 | 482/500 |
| +0 | +0.5 | 3.362 | 0.882 | 1.381 | +1.593 | 425/500 | 480/500 |

## Test wavelength sampling density

```sh
python -m dense_mlp.evaluate_resolution --data data --device cpu --threads 4
```

This compares wavelength intervals of 2, 4, and 8 nm over 1,000–1,600 nm. The solver uses all 51 angles, both polarizations, and the same held-out geometries at each interval. It selects the same wavelengths from the training reference maps and test scans. The archived checkpoint stays fixed.

The solver uses common physical wavelength grids for candidate generation, ranking, and refinement at all three intervals. Adam still samples 192 available wavelength-angle points per step. The reported 2 nm baseline uses this same protocol. The JSON output records per-grating predictions, MAE, signed errors, 90th-percentile absolute error, and joint tolerance counts. Use `--limit 5` for a quick check or `--resume` to continue a saved run.

### Wavelength sampling results on CPU

All three conditions used the same 500 test gratings, four PyTorch CPU threads, and the archived epoch-100 checkpoint. The sampling grids start at 1,000 nm and select exact points from the native scans.

| Wavelength interval | Wavelengths per angle | Period MAE (nm) | Width MAE (nm) | Height MAE (nm) | Overall MAE (nm) | All three within 5 nm | All three within 10 nm |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 nm | 301 | 2.249 | 0.741 | 1.278 | 1.423 | 442/500 | 477/500 |
| 4 nm | 151 | 2.191 | 0.693 | 1.205 | 1.363 | 447/500 | 478/500 |
| 8 nm | 76 | 2.230 | 0.675 | 1.154 | 1.353 | 436/500 | 480/500 |

The 8 nm grid retained roughly one quarter of the wavelength samples while maintaining joint success at 10 nm. Its joint success at 5 nm fell by six cases relative to the 2 nm grid. These results measure sampling density on clean simulated spectra at one grid alignment.

## Test angle sampling density

```sh
python -m dense_mlp.evaluate_resolution --data data --device cpu --threads 4 --angle-steps 1 2 5
```

This sweep keeps all 301 wavelengths at 2 nm spacing and samples the 0–50° incidence-angle grid every 1, 2, or 5 degrees. Both polarizations use the same angle subset in the training reference maps and held-out scans. The epoch-100 checkpoint stays fixed. Candidate generation, ranking, and refinement use the same 10° grid in each condition. Adam samples from the available wavelength-angle pairs. Use the 1° row from this sweep as the baseline because it shares the same search grids.

The sweep selects exact samples from clean simulated spectra with grids starting at 0°. The default output is `runs/angle_resolution_results.json`. It records the optical grids, per-grating predictions, absolute and signed error summaries, and joint tolerance counts.

### Angle sampling results on CPU

All three conditions used the same 500 test gratings, four CPU threads, PyTorch `2.15.0+cpu`, and NumPy `2.5.5`.

| Angle interval (deg) | Angles per wavelength | Period MAE (nm) | Width MAE (nm) | Height MAE (nm) | Overall MAE (nm) | All three within 5 nm | All three within 10 nm |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 51 | 2.589 | 0.776 | 1.264 | 1.543 | 438/500 | 476/500 |
| 2 | 26 | 2.643 | 0.771 | 1.283 | 1.566 | 438/500 | 474/500 |
| 5 | 11 | 2.583 | 0.792 | 1.360 | 1.578 | 436/500 | 475/500 |

At 5°, the scans contained about 78% fewer angle samples than the 1° scans. Joint success within 10 nm fell by one case, and height MAE rose by 0.096 nm.

## Test spectral blur

```sh
python -m dense_mlp.evaluate_blur --source raw_gratings --data data --device cpu
```

Pass the downloaded dataset folder that contains `aSiH/TE` and `aSiH/TM` to `--source`. The sweep applies a Gaussian with a full width at half maximum (FWHM) of 0, 2, 4, 8, or 16 nm to each held-out TE and TM scan. The Gaussian averages linear zeroth-order transmission along wavelength at each angle. The 2 nm wavelength grid, all 51 angles, the sharp training reference maps, and the epoch-100 checkpoint are fixed. No extra measurement noise is added.

The filter uses 14 extra native samples at each end of the 1,000–1,600 nm window and discards those samples afterwards. This keeps the same 301 wavelengths for every condition and avoids padding at the evaluated wavelengths. The script checks that every unfiltered test scan matches the corresponding prepared array exactly. The 2 nm FWHM kernel is narrow relative to the native sample spacing, so it is evaluated as a discrete filter on that grid.

The default output is `runs/wavelength_blur_results.json`. It records predictions, MAE, signed bias, 90th-percentile absolute error, and tolerance counts. It also reports the change in each geometry's absolute error relative to the 0 nm run, grouped into thirds by true period, width, and height. Use `--limit 5` for a quick check or `--resume` to continue a saved run.

### Spectral blur results on CPU

All conditions used the same 500 held-out geometries as the noise, calibration, and sampling sweeps. The 0 nm predictions matched the clean noise run exactly. These runs used PyTorch `2.15.0+cpu`, two CPU threads, and NumPy `2.5.5`.

| Gaussian FWHM (nm) | Period MAE (nm) | Width MAE (nm) | Height MAE (nm) | Overall MAE (nm) | All three within 5 nm | All three within 10 nm |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 2.231 | 0.751 | 1.246 | 1.409 | 443/500 | 478/500 |
| 2 | 2.126 | 0.658 | 1.117 | 1.300 | 445/500 | 483/500 |
| 4 | 2.355 | 0.848 | 1.170 | 1.458 | 449/500 | 481/500 |
| 8 | 2.036 | 0.667 | 1.120 | 1.274 | 451/500 | 484/500 |
| 16 | 2.280 | 0.704 | 1.204 | 1.396 | 444/500 | 479/500 |

Overall MAE varied between 1.274 and 1.458 nm across the blurred conditions. At 16 nm, height p90 rose from 2.622 to 2.933 nm. Height MAE increased by 0.14 nm in the tallest third (860–1,199 nm) and fell by 0.29 nm in the middle third (488–858 nm). Five gratings passed the joint 10 nm threshold only in the clean run, and six passed only at 16 nm FWHM.

In an exploratory spectral check, the frozen MLP's blurred spectrum at the true geometry had lower mean TE/TM spectral RMSE than its blurred spectrum at the fitted geometry for nine of the ten most degraded cases checked at 8 and 16 nm. The comparison uses the same surrogate as the inverse fit. Independent re-simulation requires the dataset generator's modal solver and aSi-H material file.

## Full-band training and chip4 evaluation

The full-band MLP uses simulated transmission at **500–1,700 nm every 2 nm and 0–50° every 1°**. All runs reuse the archived split of 4,000 training, 500 validation, and 500 test geometries. The 100-epoch run starts with random weights and selects its checkpoint by validation optical MSE. The short comparison gives both initializations the same 16,000 updates and selects checkpoints on 64 validation geometries.

### Key results

Both simulation columns report geometry MAE and the count with all three dimensions within 10 nm on the same 500 held-out gratings. The simulation lab grid uses 600–1,200 nm and the same angles as the full grid. The Chip4 column reports the mean absolute deviation across the three dimensions of one measured sample, relative to the approximate nominal dimensions of 300 / 185 / 465 nm.

| Training run | Simulations, full grid | Simulations, lab grid | Chip4 mean absolute deviation |
|---|---:|---:|---:|
| Fine-tune from epoch 100, 16,000 updates | 1.179 nm · 488/500 | 2.646 nm · 440/500 | 12.64 nm |
| Random initialization, 16,000 updates | 2.751 nm · 427/500 | 5.938 nm · 319/500 | 13.35 nm |
| **Random initialization, 100 epochs** | **0.610 nm · 498/500** | **1.083 nm · 484/500** | **10.49 nm** |

On the processed Chip4 scans, the 100-epoch model predicted **307.41 / 194.66 / 450.60 nm** in period, width, and height order. The absolute differences from the approximate nominal dimensions were **7.41 / 9.66 / 14.40 nm**.

### Reproduce the 100-epoch run

The [original training command](#infer-dimensions-evaluate-or-retrain) uses 1,000–1,600 nm. `full_band scratch` runs the same trainer on 500–1,700 nm.

First [prepare the paired scans](#prepare-the-paired-scans). Then run these commands from the repository root with CUDA-enabled PyTorch. Replace `raw_gratings` with your download folder if needed. Use a fresh `$run` folder to start over, or reuse it to resume.

```powershell
$run = 'runs/lab_chip4/full_band_reproduction'

python -m dense_mlp.full_band prepare --source raw_gratings --output $run
python -m dense_mlp.full_band scratch --output $run
python -m dense_mlp.full_band evaluate --output $run --models scratch_100_epochs
```

Evaluation runs on the CPU by default. To fit the [processed Chip4 scans in this repository](../measured_data/) with the same full-band checkpoint, run:

```powershell
python -m dense_mlp.full_band evaluate --output $run --models scratch_100_epochs --processed-measurements measured_data --chip-only
```

Use the folder from the finished full-band run for `$run`. This command uses 600–1,200 nm every 4 nm and 0–50° every 2°. It replaces unusable pixels with the training mean for fitting and computes spectral RMSE over usable pixels only.

If `$run` also contains the two checkpoints from `full_band pilot`, use `--models warm_start scratch_pilot scratch_100_epochs` to reproduce the full Chip4 column.

<details>
<summary>Recorded environment and Windows CUDA workaround</summary>

Training took about 51 minutes on an RTX 3050 Ti Laptop GPU with Python 3.15.2 and PyTorch `2.14.1+cu126`. The CPU evaluation used PyTorch `2.15.0+cpu`, NumPy `2.5.5`, and four threads.

If CUDA PyTorch is installed separately, use the following launcher in place of `scratch`. It also handles the shutdown crash observed on Windows.

```powershell
$cuda = Join-Path (Get-Location) 'runs/lab_chip4/cuda126'
if (-not (Test-Path "$cuda/torch")) {
    python -m pip install --no-deps --target $cuda --index-url https://download.pytorch.org/whl/cu126 'torch==2.14.1+cu126'
}
python -B -c "import os, sys; sys.path.insert(0, sys.argv.pop(1)); from dense_mlp.full_band import main; main(); sys.stdout.flush(); sys.stderr.flush(); os._exit(0)" $cuda scratch --output $run
```

</details>

### Read the outputs

Simulation evaluation writes `test_full_grid` and `test_lab_grid` to `$run/comparison.json` under `conditions.scratch_100_epochs`. The Chip4 command writes `$run/comparison_processed_chip4.json` and records the measurement grid, the fraction of filled pixels, and the geometry fit.

Training writes `scratch_100_epochs/history.csv` and saves the evaluation checkpoint at `scratch_100_epochs/checkpoints/best.pt` inside `$run`.
