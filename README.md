# Predicting grating dimensions with 2D, angle and wavelength CNNs

**Filtering along wavelength gave the best accuracy on this grid.** The wavelength CNN recovered all three dimensions within 20 nm for 366 of 500 held-out simulations. The angle CNN succeeded on 263 and the 2D CNN on 76.

Each model predicts the period, ridge width and height of an a-Si:H grating from its paired TE and TM transmission maps. All experiments use the same 151 wavelengths from 600 to 1,200 nm and 41 incidence angles from 0° to 80°. With seed 0, the split contains 4,000 training, 500 validation and 500 test gratings. The scores concern simulated gratings only.

## How the three models read a scan

| [Model](cnn_comparison/models.py) | First filter at an interior position | Trainable parameters |
|---|---|---:|
| 2D CNN | 3 wavelengths × 3 angles, TE and TM plus two coordinate maps | 6,788,742 |
| Angle CNN | 5 adjacent angles, mixing 302 channels from all wavelengths and both polarizations | 265,798 |
| Wavelength CNN | 5 adjacent wavelengths, mixing 82 channels from all angles and both polarizations | 195,398 |

The 2D model halves both axes after each convolution block. The 1D models use four residual blocks and reduce just the axis the filter moves along. The angle model has more input channels, so we also test a 51-filter version with 195,689 parameters. The comparison changes the length of the sequence and the number of input channels together. It cannot establish whether one physical variable carries more information.

## Single models

Mean absolute error (MAE) averages absolute errors in the three dimensions equally. A pass requires **each** error to be at most 20 nm. The distorted test averages ten matched draws per grating with pixel noise, gain variation, smooth intensity changes and blur along both axes.

| Model | Clean MAE (nm) | Clean pass | Distorted MAE (nm) | Distorted pass |
|---|---:|---:|---:|---:|
| 2D CNN from `main` | 22.83 | 15.2% | 22.62 | 17.1% |
| Angle CNN, 64 filters | 15.51 | 52.6% | 18.11 | 42.1% |
| Angle CNN, 51 filters | 17.07 | 46.8% | 19.36 | 40.0% |
| Wavelength CNN, 64 filters | **8.96** | **73.2%** | **9.77** | **69.8%** |

The 2D result uses the published checkpoint. The three 1D fits use the [same training procedure](cnn_comparison/train.py) with a 100-epoch schedule, bench augmentation and a head that predicts means and variances. All scores evaluate the point predictions. With 64 filters, the wavelength CNN led the angle CNN by 20.6 percentage points on clean scans (paired 95% interval 15.6–25.6) and 27.7 points on distorted scans (24.5–31.0).

## Longer runs and averages

The [longer runs](cnn_comparison/ensemble.py) use smooth L1 loss and bench augmentation. Seeds 72, 71 and 73 correspond to 64, 48 and 48 filters and 400, 250 and 350 epochs. Predictions are averaged in nanometers. The wavelength CNN outperformed the angle CNN in all three configurations.

| Model average | Clean MAE (nm) | Clean pass | Distorted MAE (nm) | Distorted pass |
|---|---:|---:|---:|---:|
| Three angle CNNs | 11.41 | 66.6% | 12.78 | 61.6% |
| Three wavelength CNNs | **7.47** | **80.6%** | **8.31** | **76.7%** |
| Equal average of both groups | 8.11 | 77.8% | 9.07 | 73.8% |

## Check the archived results offline

Run these commands from the repository root. Verification uses only NumPy and the three files in [results](results).

```sh
python -m pip install "numpy>=2.0"
python -B -m cnn_comparison.verify
```

The [verifier](cnn_comparison/verify.py) checks the split, averages, 28 metric rows and 48 paired intervals. [held_out.npz](results/held_out.npz) contains the 500 simulation indices, reference dimensions and predictions. Each prediction array has shape `[11, 500, 3]`. The first slice is clean and the other ten use bench seeds 7 through 16. [metrics.csv](results/metrics.csv) includes errors by dimension and joint 5, 10 and 20 nm pass rates. [paired.csv](results/paired.csv) reports model B minus model A using 10,000 paired bootstrap resamples of the 500 gratings. The intervals condition on the fitted models and this split.

## Retrain and evaluate

The [data loader](cnn_comparison/helpers.py) expects the paired simulations in `Dataset/aSiH/{TE,TM}` or the original grid cache in `cache/`. Set `CNN_DATA_ROOT` to the directory containing those folders to reuse an existing download. For a fresh download, the pinned [primary release](https://huggingface.co/datasets/phdmustafayucel/ridge-grating-transmission/tree/2fed86864a0ad7a2385be2e9bfc301c0a69ac731) has 500 TE files. The [earlier release](https://huggingface.co/datasets/phdmustafayucel/rectangular_ridges/tree/b97d341ca60ad8731686161b962da9525164ec69/aSiH/TE) supplies the remaining 4,500. The loader checks geometry order before using the fixed split.

```sh
python -m pip install -r requirements.txt huggingface_hub
hf download phdmustafayucel/ridge-grating-transmission --repo-type dataset --revision 2fed86864a0ad7a2385be2e9bfc301c0a69ac731 --local-dir . --include "Dataset/aSiH/*" "models/cnn.pt"
hf download phdmustafayucel/rectangular_ridges --repo-type dataset --revision b97d341ca60ad8731686161b962da9525164ec69 --local-dir Dataset --include "aSiH/TE/*" --exclude "aSiH/TE/*_g0[0-4]*.npz"
```

For the single-model comparison using the published 2D checkpoint, run

```sh
python -B -m cnn_comparison.train --models wave_64 angle_64 angle_51
python -B -m cnn_comparison.evaluate --reference models/cnn.pt
```

To train all four single models from scratch, run `python -B -m cnn_comparison.train` in an empty model directory and omit `--reference` when evaluating. Existing weights are reused. For a separate run, pass a fresh path via `--out` to each trainer and `--models` to the evaluator.

To include the six longer runs, use a CUDA-enabled PyTorch installation and run

```sh
python -B -m cnn_comparison.ensemble
python -B -m cnn_comparison.evaluate --reference models/cnn.pt --ensembles
python -B -m cnn_comparison.verify --results runs/evaluated
```

New scores go to `runs/evaluated/`. Retraining and random draws can vary by device. The archived results used PyTorch 2.11 on CUDA. The 2D model, data processing and trainer derive from `main` at `77c1641`. The residual encoder derives from `cnn-increased-capacity` at `d32847a`. This branch runs independently of either checkout.
