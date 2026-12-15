# Dense MLP experiments

This package uses the forward MLP, fixed train/validation/test split, and inverse search from [`54c8205`](https://github.com/seragurbuz/cs-433-project-2/tree/54c8205ecf13c4d9085bd0043443567a544840c8/dense_mlp). The robustness sweeps use the original [1000–1600 nm checkpoint](artifacts/epoch_100.pt) on 500 simulated gratings. The [500–1700 nm checkpoint](artifacts/full_band_best.pt) is available for the full-band simulation and Chip4 evaluations. Both checkpoints use incidence angles from 0 to 50°.

## Held-out geometry recovery

The [forward MLP](model.py) takes period, width divided by period, height, wavelength and angle. Four hidden layers of 128 SiLU units predict the TE and TM transmission fractions. The [inverse search](inverse.py) starts from the four closest training scans and six candidates selected from 16,384 Sobol samples. It optimizes the dimensions for 80 steps with the network frozen, then refines the best candidate for 48 steps using Huber loss.

On the 301 × 51 grid, the epoch-100 model recovered **all three dimensions within 20 nm for 496/500 held-out gratings (99.2%)**. At 10 nm, 481 passed. At 5 nm, 447 passed. Mean absolute error (MAE) was 2.342 nm for period, 0.861 nm for width and 1.205 nm for height, averaging 1.469 nm.

The [predictions](artifacts/test_predictions.csv), [metrics](artifacts/metrics.json), [training configuration](artifacts/config.json) and [training history](artifacts/history.csv) come from the original `dense-mlp` run at `5e60f6d`. The [split](artifacts/split.npz) reserves 4,000 geometries for training, 500 for validation and 500 for testing. The inverse search samples optical coordinates in batches, so query order and device can affect the estimates.

## Set up and check the archived model

Use Python 3.11 or later. Run these commands from the [repository root](../../README.md).

```powershell
python -m pip install -r requirements.txt
python -m experiments.dense_mlp.predict --point 710 257 145 1300 20
```

The point prediction uses the bundled checkpoint and returns approximately `0.4603` TE and `0.9779` TM. For geometry recovery, use the shared `Dataset/aSiH/` directory with all 5,000 simulated TE/TM pairs. The preparation step verifies the geometry order and the hashes of the cropped arrays before saving them in `data/dense_mlp/`. These arrays are specific to the archived checkpoint and split.

```powershell
python -m experiments.dense_mlp.prepare
python -m experiments.dense_mlp.evaluate --output runs/dense_mlp/test_predictions.csv
```

After preparation, fit one held-out grating directly from its native TE and TM scans. On CPU the estimate was approximately 685.23 / 216.14 / 228.54 nm for the simulated 685 / 216 / 229 nm grating.

```powershell
python -m experiments.dense_mlp.predict --scans Dataset/aSiH/TE/aSiH_TE_g0154_P685_w216_h229.npz Dataset/aSiH/TM/aSiH_TM_g0154_P685_w216_h229.npz --device cpu
```

If TE files are missing, [complete the shared dataset](../cnn_comparison/README.md#retrain-and-evaluate) before preparation. To retrain the original model on CUDA, run `python -m experiments.dense_mlp.train`. It saves checkpoints and training history in `runs/dense_mlp/train/` and resumes an existing run. Use a fresh `--output` directory to start over.

## Run the robustness sweeps

```powershell
python -m experiments.dense_mlp.evaluate_noise --device cpu --sigmas 0.001 0.005 0.01 --seeds 0 1 2 3 4 --output runs/dense_mlp/noise_iid_five_seeds.json
python -m experiments.dense_mlp.evaluate_noise --device cpu --noise-mode gain --sigmas 0.01 0.02 --seeds 0 1 2 3 4 --output runs/dense_mlp/noise_gain_five_seeds.json
python -m experiments.dense_mlp.evaluate_calibration --device cpu --threads 4
python -m experiments.dense_mlp.evaluate_resolution --device cpu --threads 4 --wavelength-steps 2 4 8
python -m experiments.dense_mlp.evaluate_resolution --device cpu --threads 4 --angle-steps 1 2 5
python -m experiments.dense_mlp.evaluate_blur --device cpu
```

Each command saves a JSON report under `runs/dense_mlp/`. Add `--limit 5` for a quick check and `--resume` to continue a matching sweep.

### Robustness results

The [full robustness tables](robustness.md) report errors by dimension, signed calibration bias and joint pass rates for all tested noise, gain, calibration, sampling and blur settings. On the same 500 test gratings, 2% gain variation reduced joint recovery within 10 nm from 95.60% to 86.72%. Increasing the wavelength step from 2 to 8 nm changed the count from 477 to 480 in its own sweep.

## Compare optical coverage on Chip4

```powershell
python -m experiments.dense_mlp.evaluate_coverage --baseline-only
python -m experiments.dense_mlp.evaluate_coverage
```

The baseline fits the original checkpoint over the 1000–1200 nm overlap and 0–50°. The second command fine-tunes on simulated maps at 600–1200 nm and 0–80° for 16,000 updates, then fits the processed Chip4 maps on the overlap, with wavelength coverage extended, with angle coverage extended, and with both extended. The preprocessing uses the same repository loader as `mlp_dense.py`. Results and the pilot checkpoint are saved under `runs/dense_mlp/coverage/`.

### Chip4 coverage results

These results use the saved 16,000-update pilot and the processed Chip4 maps. All four fine-tuned rows use the same weights. The wavelength and angle spacing are 2 nm and 1° in every row.

| Checkpoint and fit window | Wavelength (nm) | Angle (°) | Estimated `P` (nm) | Estimated `w` (nm) | Estimated `h` (nm) |
|---|---:|---:|---:|---:|---:|
| Original, overlap only | 1000–1200 | 0–50 | 462.44 | 124.28 | 552.59 |
| Fine-tuned, overlap only | 1000–1200 | 0–50 | 452.15 | 128.58 | 544.11 |
| Fine-tuned, wider wavelength range | 600–1200 | 0–50 | 305.36 | 198.02 | 445.99 |
| Fine-tuned, wider angle range | 1000–1200 | 0–80 | 446.64 | 95.03 | 192.07 |
| Fine-tuned, both ranges extended | 600–1200 | 0–80 | 303.16 | 199.69 | 443.41 |

For this specimen, adding shorter wavelengths moved the period estimate close to the SEM measurement of 301 nm on both angle ranges.

## Evaluate the bundled full-band checkpoint

The bundled weights come from the 100-epoch run trained from scratch on simulations at 500–1700 nm and 0–50°. The checkpoint was selected by validation optical MSE. To predict transmission at an optical point, use the checkpoint directly.

```powershell
python -m experiments.dense_mlp.predict --checkpoint experiments/dense_mlp/artifacts/full_band_best.pt --point 710 257 145 800 20
```

To evaluate geometry recovery on the 500 held-out simulations and on [Chip4](../../measured_data/), first prepare the pinned simulation data as described above. Then prepare the full-band reference arrays once and run the evaluator on CPU. The evaluator uses the bundled checkpoint with a fresh `$run` folder.

```powershell
$run = 'runs/dense_mlp/full_band_eval'
python -m experiments.dense_mlp.full_band prepare --output $run
python -m experiments.dense_mlp.full_band evaluate --output $run --models scratch_100_epochs --processed-measurements measured_data
```

Add `--chip-only` for the real specimen alone. Omit `--processed-measurements measured_data` for the two simulation grids alone. Evaluation writes `comparison_processed_chip4.json` when Chip4 is included and `comparison.json` for simulation-only evaluation.

## Retrain and compare full-band models

```powershell
$run = 'runs/dense_mlp/full_band_results'
python -m experiments.dense_mlp.full_band prepare --output $run
python -m experiments.dense_mlp.full_band pilot --output $run
python -m experiments.dense_mlp.full_band scratch --output $run
python -m experiments.dense_mlp.full_band evaluate --output $run --models warm_start scratch_pilot scratch_100_epochs --processed-measurements measured_data
```

The pilots compare warm and random initialization at 16,000 updates. The `scratch` command trains for 100 epochs and requires CUDA. Once that run is complete, evaluation uses its validation-selected checkpoint from `$run/scratch_100_epochs/checkpoints/best.pt`.

### Full-band results

Both simulation columns use the same 500 held-out gratings. A cell such as `0.610 nm · 498/500` gives the overall MAE and the count of gratings with all three dimensions within 10 nm. The first simulation column uses the model's training wavelength range. The second keeps only the wavelengths shared with the Chip4 measurement. This gives 1000–1200 nm for the original model and 600–1200 nm for the full-band models. All simulation grids use 2 nm and 1° spacing.

**Chip4 uses a historical reference.** The last column averages the absolute differences in `P`, `w` and `h` from the approximate dimensions **300 / 185 / 465 nm** used in this experiment (`--nominal`). The [main analysis](../../README.md#results) uses a physical fit to the same maps of **302 / 199 / 446 nm**. These references differ, so the reported deviations cannot be compared directly. The original model uses the overlap at 2 nm and 1° spacing. The full-band models use the lab window at 4 nm and 2° spacing.

| Training setup | Simulations, training wavelength range | Simulations, overlap with Chip4 wavelengths | Chip4, mean absolute deviation from historical reference |
|---|---:|---:|---:|
| Original checkpoint, 1000–1600 nm | 1.409 nm · 478/500 | 2.911 nm · 428/500 (overlap) | 103.58 nm (overlap) |
| Fine-tune, 16,000 updates | 1.179 nm · 488/500 | 2.646 nm · 440/500 | 12.64 nm |
| From scratch, 16,000 updates | 2.751 nm · 427/500 | 5.938 nm · 319/500 | 13.35 nm |
| **From scratch, 100 epochs** | **0.610 nm · 498/500** | **1.083 nm · 484/500** | **10.49 nm** |

The [coverage comparison](#chip4-coverage-results) shows how the available wavelengths affect the period estimate. The bundled full-band checkpoint estimated **`P = 307.41 nm`, `w = 194.66 nm`, and `h = 450.60 nm`** from the processed Chip4 maps.
