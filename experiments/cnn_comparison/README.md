# Predicting grating dimensions with 2D, angle and wavelength CNNs

**Filtering along wavelength gave the best accuracy on this grid.** The wavelength CNN recovered all three dimensions within 20 nm for 366 of 500 held-out simulations. The angle CNN succeeded on 263 and the 2D CNN on 76.

Each model predicts the period, ridge width and height of an a-Si:H grating from its paired TE and TM transmission maps. The filter-direction comparison uses 151 wavelengths from 600 to 1,200 nm and 41 incidence angles from 0° to 80°. With seed 0, the split contains 4,000 training, 500 validation and 500 test gratings. The scores concern simulated gratings only.

The 73.2% single-model and 80.6% ensemble scores below belong to the archived comparison.
The [main CNN results](../../README.md#results) come from separate training runs on the same grid.
For a paired comparison with the angle and 2D models, use the predictions in this folder.
The [single-model trainer](train.py) keeps the benchmark settings fixed at 100 epochs,
a peak learning rate of 0.002 and weight decay of 0.0001. Its loss and schedule follow
the main MLP training loop, which uses different defaults.

Two related comparisons use the same 500 test geometries. The [released checkpoints](#released-mlp-and-cnns)
give the direct MLP and CNN results on the laboratory grid. The [wavelength coverage study](coverage/README.md)
varies the input grid and retrains the ensemble each time. All three studies evaluate the same dimensions.

## How the three models read a scan

| [Model](models.py) | First filter at an interior position | Trainable parameters |
|---|---|---:|
| 2D CNN | 3 wavelengths × 3 angles, TE and TM plus two coordinate maps | 6,788,742 |
| Angle CNN | 5 adjacent angles, mixing 302 channels from all wavelengths and both polarizations | 265,798 |
| Wavelength CNN | 5 adjacent wavelengths, mixing 82 channels from all angles and both polarizations | 195,398 |

The 2D model halves both axes after each convolution block. The 1D models use the [same residual encoder](../shared/residual_cnn.py) as the [sparse-grid CNN](../sparse_cnn/README.md). Its four residual blocks operate along the selected axis. The angle model has more input channels, so we also test a 51-filter version with 195,689 parameters. The comparison changes the length of the sequence and the number of input channels together. It cannot establish whether one physical variable carries more information.

## Single models

Mean absolute error (MAE) averages absolute errors in the three dimensions equally. A pass requires **each** error to be at most 20 nm. The distorted test averages ten matched draws per grating with pixel noise, gain variation, smooth intensity changes and blur along both axes.

| Model | Clean MAE (nm) | Clean pass | Distorted MAE (nm) | Distorted pass |
|---|---:|---:|---:|---:|
| Original 2D CNN | 22.83 | 15.2% | 22.62 | 17.1% |
| Angle CNN, 64 filters | 15.51 | 52.6% | 18.11 | 42.1% |
| Angle CNN, 51 filters | 17.07 | 46.8% | 19.36 | 40.0% |
| Wavelength CNN, 64 filters | **8.96** | **73.2%** | **9.77** | **69.8%** |

The 2D result uses the published checkpoint. The three 1D fits use the [same training procedure](train.py) with a 100-epoch schedule, bench augmentation and a head that predicts means and variances. All scores evaluate the point predictions. With 64 filters, the wavelength CNN led the angle CNN by 20.6 percentage points on clean scans (paired 95% interval 15.6–25.6) and 27.7 points on distorted scans (24.5–31.0).

## Longer runs and averages

The [longer runs](ensemble.py) use smooth L1 loss and bench augmentation. Seeds 72, 71 and 73 correspond to 64, 48 and 48 filters and 400, 250 and 350 epochs. Predictions are averaged in nanometers. The wavelength CNN outperformed the angle CNN in all three configurations.

| Model average | Clean MAE (nm) | Clean pass | Distorted MAE (nm) | Distorted pass |
|---|---:|---:|---:|---:|
| Three angle CNNs | 11.41 | 66.6% | 12.78 | 61.6% |
| Three wavelength CNNs | **7.47** | **80.6%** | **8.31** | **76.7%** |
| Equal average of both groups | 8.11 | 77.8% | 9.07 | 73.8% |

## Released MLP and CNNs

The table below uses the [published weights](https://huggingface.co/datasets/phdmustafayucel/ridge-grating-transmission/tree/775f01c7ba7cd2a57d9c37eb3449f54dd90df84e/models).
Each test map has one clean version and one shared draw of simulated bench effects (seed 7, PyTorch 2.11 on CUDA).
A pass requires all three dimensions within 20 nm. Errors are mean absolute errors in nm for period, width and height.

| Checkpoint | Clean MAE | Clean passes | Bench MAE | Bench passes |
|---|---|---:|---|---:|
| Direct MLP | 13.6 / 5.6 / 7.6 | 376 (75.2%) | 14.9 / 6.4 / 8.9 | 348 (69.6%) |
| Wavelength CNN, light | 8.2 / 4.8 / 12.3 | 378 (75.6%) | 30.1 / 23.0 / 64.8 | 69 (13.8%) |
| Wavelength CNN, bench | 7.8 / 5.1 / 15.4 | 351 (70.2%) | 8.7 / 5.7 / 17.4 | 325 (65.0%) |
| Three wavelength CNNs | 7.0 / 3.9 / 11.6 | 403 (80.6%) | 7.7 / 4.7 / 13.0 | 392 (78.4%) |

The direct MLP passed more gratings than the single bench-trained CNN on both tests. The ensemble passed the most.
The filter-direction study above uses separately trained models and averages ten distorted draws. Its clean ensemble
score also happens to be 80.6%. For a comparison of filter directions, use its matched rows together.

[released.npz](results/released.npz) stores test IDs, true dimensions and four prediction arrays of shape
`[2, 500, 3]`, ordered clean then distorted. The verifier checks the test IDs and dimensions against the
filter-direction archive and recomputes the eight rows of [released.csv](results/released.csv).

```sh
python -B -m experiments.cnn_comparison.released
```

To repeat inference, install the [experiment requirements](../requirements.txt) and prepare the 5,000 paired
simulations as described below. From the repository root, download just the four weights into a separate folder.
The evaluator checks their SHA-256 hashes and writes new scores to `runs/cnn_comparison/released/`.
Random draws can differ between devices. This command reads only simulations and model weights.

```sh
hf download phdmustafayucel/ridge-grating-transmission models/mlp.pt models/cnn1d_plain.pt models/cnn1d.pt models/cnn1d_ensemble.pt --repo-type dataset --revision 775f01c7ba7cd2a57d9c37eb3449f54dd90df84e --local-dir runs/released
python -B -m experiments.cnn_comparison.released --models runs/released/models
```

## Check the archived results offline

Run these commands from the repository root. The filter-direction check uses NumPy and the three files listed below in [results](results).

```sh
python -m pip install "numpy>=2.0"
python -B -m experiments.cnn_comparison.verify
```

The [verifier](verify.py) checks the split, averages, 28 metric rows and 48 paired intervals. [held_out.npz](results/held_out.npz) contains the 500 simulation indices, reference dimensions and predictions. Each prediction array has shape `[11, 500, 3]`. The first slice is clean and the other ten use bench seeds 7 through 16. [metrics.csv](results/metrics.csv) includes errors by dimension and joint 5, 10 and 20 nm pass rates. [paired.csv](results/paired.csv) reports model B minus model A using 10,000 paired bootstrap resamples of the 500 gratings. The intervals condition on the fitted models and this split.

## Retrain and evaluate

Install the [project dependencies](../../README.md#install-and-get-the-data) and the [experiment dependencies](../README.md) from the repository root. The [current CNN](../../cnn.py) uses a wavelength filter. This study retains the earlier 2D architecture, comparison models and evaluation procedure so the original scores can be checked independently.

The [data loader](helpers.py) expects the paired simulations in `Dataset/aSiH/{TE,TM}` or the original grid cache in `cache/`. Set `CNN_DATA_ROOT` to the directory containing those folders to reuse an existing download. If all 5,000 TE/TM pairs and the original `models/cnn.pt` are already present, skip the download. The pinned [primary release](https://huggingface.co/datasets/phdmustafayucel/ridge-grating-transmission/tree/2fed86864a0ad7a2385be2e9bfc301c0a69ac731) has 500 TE files. The [earlier release](https://huggingface.co/datasets/phdmustafayucel/rectangular_ridges/tree/b97d341ca60ad8731686161b962da9525164ec69/aSiH/TE) supplies the remaining 4,500. The loader checks geometry order before using the fixed split.

```sh
hf download phdmustafayucel/ridge-grating-transmission --repo-type dataset --revision 2fed86864a0ad7a2385be2e9bfc301c0a69ac731 --local-dir . --include "Dataset/aSiH/*" "models/cnn.pt"
hf download phdmustafayucel/rectangular_ridges --repo-type dataset --revision b97d341ca60ad8731686161b962da9525164ec69 --local-dir Dataset --include "aSiH/TE/*" --exclude "aSiH/TE/*_g0[0-4]*.npz"
```

If an earlier run cached fewer than 5,000 pairs, move `cache/aSiH_600-1200nm_151_0-80deg_41.npz` aside after completing the download. The loader rebuilds it from the files on the next run.

For the single-model comparison using the published 2D checkpoint, run

```sh
python -B -m experiments.cnn_comparison.train --models wave_64 angle_64 angle_51
python -B -m experiments.cnn_comparison.evaluate --reference models/cnn.pt
```

To train all four single models from scratch, run `python -B -m experiments.cnn_comparison.train` in an empty model directory and omit `--reference` when evaluating. The trainers reuse existing weights under `runs/cnn_comparison/models/`. For a separate run, pass a fresh path via `--out` to each trainer and `--models` to the evaluator.

To include the six longer runs, use a CUDA-enabled PyTorch installation and run

```sh
python -B -m experiments.cnn_comparison.ensemble
python -B -m experiments.cnn_comparison.evaluate --reference models/cnn.pt --ensembles
python -B -m experiments.cnn_comparison.verify --results runs/cnn_comparison/evaluated
```

New scores go to `runs/cnn_comparison/evaluated/`. Retraining and random draws can vary by device. The archived results used PyTorch 2.11 on CUDA. The 2D model, data processing and trainer derive from `main` at `77c1641`. The residual encoder derives from `cnn-increased-capacity` at `d32847a`. The archived predictions and comparison scripts come from `cnn-comparison` at `92b3339`.
