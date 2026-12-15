# Wavelength coverage and sampling density

On 500 matched clean simulations, narrowing the wavelength range from 500–1,700 to 600–1,200 nm cost
98 successful reconstructions. Denser sampling within the narrower window recovered three on balance.
A success requires period, ridge width and height **each** to be within 20 nm of the true value.

| Grid | Wavelengths (nm) | Steps in wavelength and angle | Samples per polarization | Overall MAE (nm) | Within 20 nm |
|---|---|---|---|---:|---:|
| `wide` | 500–1,700 | 20 nm, 10° | 61 × 9 | 3.69 | 478/500 (95.6%) |
| `crop` | 600–1,200 | 20 nm, 10° | 31 × 9 | 8.13 | 380/500 (76.0%) |
| `main` | 600–1,200 | 4 nm, 2° | 151 × 41 | 7.70 | 383/500 (76.6%) |

The paired change from `wide` to `crop` was −19.6 percentage points (95% interval −23.4 to −15.6).
From `crop` to `main` it was +0.6 points (−4.0 to +5.0). The second comparison changes both sampling
steps and the network's input channel count. Its interval includes zero. These percentile intervals
resample the same 500 test geometries in pairs 10,000 times (seed 312), conditional on the fitted models.

## Matched conditions

All grids span 0–80°. We matched the 5,000 simulations by period, width and height and checked every
TE and TM value shared by the grids. The seed-0 split has 4,000 training, 500 validation and 500 test
geometries, identical to the [architecture comparison](../README.md). We retrained three wavelength
CNNs per grid with the same [schedules](../ensemble.py). Seeds 72, 71 and 73 use 64, 48 and 48 filters,
400, 250 and 350 epochs, and additive Gaussian training noise with standard deviations of 0.004, 0.006
and 0.008 in transmission. We selected the lowest clean validation MAE at ten-epoch intervals and
averaged the decoded predictions in nm. Overall MAE weights all three dimensions equally.

Here `main` names the **grid**. The [bench-trained ensemble](../../../README.md#results) used different
augmentation and validation conditions. The [five-fold 95.72% result](../../sparse_cnn/README.md) used a
different split. The wider grid extends beyond the measured spectrum, so these results concern simulations.

## Check the saved results

Run from the repository root with NumPy. No weights or simulation downloads are needed.

```sh
python -B -m experiments.cnn_comparison.coverage.verify
```

[held_out.npz](results/held_out.npz) contains the test indices, true dimensions and three arrays of
predictions in nm, each ordered by seed, test geometry and dimension. The verifier checks the IDs and
truth against the [existing test split](../results/held_out.npz), rebuilds the ensembles and checks
[all 12 score rows](results/metrics.csv) and [four paired intervals](results/paired.csv).

## Retrain

Use the [paired dataset instructions](../README.md#retrain-and-evaluate) for all 5,000 TE and TM
simulations. The coverage runs need a CUDA build of PyTorch and no pretrained weights.

```sh
python -B -m experiments.shared.prepare --source Dataset
python -B -m experiments.cnn_comparison.coverage.train
python -B -m experiments.cnn_comparison.coverage.verify --results runs/cnn_comparison/coverage
```

The trainer also accepts `--staging` for [previously prepared](../../shared/README.md) sparse arrays.
Use `--out` and the matching `--results` to run again in a fresh directory. Training can vary by device.
