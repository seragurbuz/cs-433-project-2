# Dense MLP experiments

This package uses the forward MLP, fixed train/validation/test split, and inverse search from [`54c8205`](https://github.com/seragurbuz/cs-433-project-2/tree/54c8205ecf13c4d9085bd0043443567a544840c8/dense_mlp). The robustness sweeps use the original [1000–1600 nm checkpoint](artifacts/epoch_100.pt) on 500 simulated gratings. The [500–1700 nm checkpoint](artifacts/full_band_best.pt) is available for the full-band simulation and Chip4 evaluations. Both checkpoints use incidence angles from 0 to 50°.

## Set up and check the archived model

Run these commands from the repository root.

```powershell
python -m pip install -r requirements.txt
python -m dense_mlp_experiment.predict --point 710 257 145 1300 20
```

The point prediction uses the bundled checkpoint and returns approximately `0.4603` TE and `0.9779` TM. For geometry recovery, prepare the pinned 5,000-grating simulation release or reuse its verified `data/` arrays.

```powershell
hf download phdmustafayucel/rectangular_ridges --repo-type dataset --revision b97d341ca60ad8731686161b962da9525164ec69 --include "aSiH/T*/*" --local-dir raw_gratings
python -m dense_mlp_experiment.prepare --source raw_gratings --output data
python -m dense_mlp_experiment.evaluate --data data --output runs/dense_mlp_test_predictions.csv
```

## Run the robustness sweeps

```powershell
python -m dense_mlp_experiment.evaluate_noise --device cpu --sigmas 0.001 0.005 0.01 --seeds 0 1 2 3 4 --output runs/noise_iid_five_seeds.json
python -m dense_mlp_experiment.evaluate_noise --device cpu --noise-mode gain --sigmas 0.01 0.02 --seeds 0 1 2 3 4 --output runs/noise_gain_five_seeds.json
python -m dense_mlp_experiment.evaluate_calibration --device cpu
python -m dense_mlp_experiment.evaluate_resolution --device cpu --wavelength-steps 2 4 8
python -m dense_mlp_experiment.evaluate_resolution --device cpu --angle-steps 1 2 5
python -m dense_mlp_experiment.evaluate_blur --source raw_gratings --device cpu
```

The noise draws vary measurement perturbations on the fixed test set. Gain is shared across both polarization maps for each grating. Calibration tests apply one signed wavelength or angle offset at a time. The sampling sweeps select the same optical coordinates from reference and test maps. The blur sweep applies a Gaussian along wavelength at the original spacing and reads native scans for the filter margins. Each command saves a JSON report under `runs/`. Add `--limit 5` for a quick check and `--resume` to continue a matching sweep.

### Robustness results

These CPU runs use the same 500 held-out gratings. MAE averages the absolute errors in `P`, `w`, and `h`. The noise and gain rows report the mean ± sample standard deviation across five draws. Each arrow compares a sweep with its own reference grid.

| Experiment | Condition | Overall MAE (nm) |
|---|---|---:|
| Noise reference | Clean | 1.409 |
| IID pixel noise | σ = 0.001 / 0.005 / 0.010 | 1.353 ± 0.033 / 1.430 ± 0.069 / 1.409 ± 0.097 |
| Shared TE/TM gain | σ = 1% / 2% | 2.036 ± 0.083 / 2.968 ± 0.066 |
| Wavelength sampling | 2 → 8 nm spacing | 1.423 → 1.353 |
| Angle sampling | 1° → 5° spacing | 1.543 → 1.578 |
| Gaussian spectral blur | 0 → 16 nm FWHM | 1.409 → 1.396 |

With 2% gain variation, joint recovery within 10 nm fell from 95.6% on clean maps to 86.7% on average.

The calibration table shows the cropped clean reference and the offset with the largest period error on each axis.

| Calibration condition | Overall MAE (nm) | Period MAE (nm) |
|---|---:|---:|
| Clean, cropped grid | 1.410 | 2.245 |
| +2 nm wavelength offset | 1.896 | 2.836 |
| −0.5° angle offset | 2.042 | 3.628 |

## Compare optical coverage on Chip4

```powershell
python -m dense_mlp_experiment.evaluate_coverage --data data --baseline-only
python -m dense_mlp_experiment.evaluate_coverage --data data --source raw_gratings
```

The baseline fits the original checkpoint over the 1000–1200 nm overlap and 0–50°. The second command fine-tunes on simulated maps at 600–1200 nm and 0–80° for 16,000 updates, then fits the processed Chip4 maps on the overlap, with wavelength coverage extended, with angle coverage extended, and with both extended. The preprocessing uses the same repository loader as `mlp_dense.py`. Results and the pilot checkpoint are saved under `runs/dense_mlp_coverage/`.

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
python -m dense_mlp_experiment.predict --checkpoint dense_mlp_experiment/artifacts/full_band_best.pt --point 710 257 145 800 20
```

To evaluate geometry recovery on the 500 held-out simulations and on [Chip4](../measured_data/), first prepare the pinned simulation data as described above. Then prepare the full-band reference arrays once and run the evaluator on CPU. The evaluator uses the bundled checkpoint with a fresh `$run` folder.

```powershell
$run = 'runs/dense_mlp_full_band_eval'
python -m dense_mlp_experiment.full_band prepare --source raw_gratings --output $run
python -m dense_mlp_experiment.full_band evaluate --output $run --models scratch_100_epochs --processed-measurements measured_data
```

Add `--chip-only` for the real specimen alone. Omit `--processed-measurements measured_data` for the two simulation grids alone. Evaluation writes `comparison_processed_chip4.json` when Chip4 is included and `comparison.json` for simulation-only evaluation.

## Retrain and compare full-band models

```powershell
$run = 'runs/lab_chip4/full_band_results'
python -m dense_mlp_experiment.full_band prepare --source raw_gratings --output $run
python -m dense_mlp_experiment.full_band pilot --output $run
python -m dense_mlp_experiment.full_band scratch --output $run
python -m dense_mlp_experiment.full_band evaluate --output $run --models warm_start scratch_pilot scratch_100_epochs --processed-measurements measured_data
```

The pilots compare warm and random initialization at 16,000 updates. The `scratch` command trains for 100 epochs and requires CUDA. Once that run is complete, evaluation uses its validation-selected checkpoint from `$run/scratch_100_epochs/checkpoints/best.pt`.

### Full-band results

Both simulation columns use the same 500 held-out gratings. A cell such as `0.610 nm · 498/500` gives the overall MAE and the count of gratings with all three dimensions within 10 nm. The first simulation column uses the model's training wavelength range. The second keeps only the wavelengths shared with the Chip4 measurement. This gives 1000–1200 nm for the original model and 600–1200 nm for the full-band models. All simulation grids use 2 nm and 1° spacing.

The Chip4 column gives the mean absolute deviation across `P`, `w`, and `h` from the approximate nominal dimensions of one measured grating, 300 / 185 / 465 nm. The original model uses the overlap at 2 nm and 1° spacing. The full-band models use the lab window at 4 nm and 2° spacing.

| Training setup | Simulations, training wavelength range | Simulations, overlap with Chip4 wavelengths | Real Chip4, mean absolute deviation |
|---|---:|---:|---:|
| Original checkpoint, 1000–1600 nm | 1.409 nm · 478/500 | 2.911 nm · 428/500 (overlap) | 103.58 nm (overlap) |
| Fine-tune, 16,000 updates | 1.179 nm · 488/500 | 2.646 nm · 440/500 | 12.64 nm |
| From scratch, 16,000 updates | 2.751 nm · 427/500 | 5.938 nm · 319/500 | 13.35 nm |
| **From scratch, 100 epochs** | **0.610 nm · 498/500** | **1.083 nm · 484/500** | **10.49 nm** |

The [coverage comparison](#chip4-coverage-results) shows how the available wavelengths affect the period estimate. The bundled full-band checkpoint estimated **`P = 307.41 nm`, `w = 194.66 nm`, and `h = 450.60 nm`** from the processed Chip4 maps.
