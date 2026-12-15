# Kernel ridge regression and early CNN comparisons

How much geometry information can we recover just by comparing spectra? This
experiment estimates grating period, width and height with a nearest-spectrum
baseline and kernel ridge regression. The kernel gives more weight to training
examples with similar maps. A validation set selects its bandwidth and
regularization.

The [original report](ridge_grating_inverse_model_report.pdf) covers this baseline,
an early 2D CNN and follow-up tests with reflection. All the inputs are
simulations. The full grid contains 601 wavelengths from 500 to 1700 nm and
81 incidence angles from 0° to 80°. The grid and held-out geometries differ from
those used for the main 1D CNN.

## Reproduce the kernel comparison

Follow the [repository setup](../../README.md#install-and-get-the-data) and run
these commands from the repository root. The scripts read `Dataset/aSiH/TE`
and `Dataset/aSiH/TM`. Use `--root` to specify another folder containing
`aSiH/`. All default outputs go under `runs/ridge/`.

The first comparison needs 700 complete TE/TM pairs. If the download has only 500 TE
files, [complete the TE simulations](../cnn_comparison/README.md#retrain-and-evaluate) first.

```sh
python -m experiments.ridge.compare_models --method kernel
```

The comparison uses zero-order transmission (`T0`) for the first 700 paired
simulations, with 560 for training, 70 for validation and 70 for testing
(seed 0). The table shows mean absolute error in nm on the same 70 test
gratings for all three inputs.

| Kernel ridge input | Period | Width | Height |
|---|---:|---:|---:|
| TE | 56.58 | 34.16 | 103.15 |
| TM | 45.75 | 26.54 | 111.71 |
| TE + TM | 34.54 | 27.05 | 90.76 |

Pairing TE and TM gave the lowest period and height errors among the kernel
models. For height alone, the nearest paired spectrum did better at 56.00 nm.
See `runs/ridge/comparison/kernel_results.json` for both methods. Pass
`--limit 40` for a quick test on a smaller sample. Changing the limit also
changes the split.

## Train and use a single-polarization model

The pilot used the first 183 TE simulations. The following commands plot an
example, compare a full map with a single angle and predict the first held-out
geometry for this split.

```sh
python -m experiments.ridge.plot_spectrum --index 0 --angle 0 --output runs/ridge/te_spectrum.png
python -m experiments.ridge.inverse_model train --limit 183 --model runs/ridge/te_map.npz
python -m experiments.ridge.inverse_model train --limit 183 --angle 0 --model runs/ridge/te_angle0.npz
python -m experiments.ridge.inverse_model predict Dataset/aSiH/TE/aSiH_TE_g0115_P259_w90_h732.npz --model runs/ridge/te_map.npz
```

Without `--limit`, the single-polarization trainer uses all available files.
For a different split, use the first held-out index printed after training.
Prediction also accepts a `.npy` file of linear power ratios with the training
grid and polarization. A full map has shape `(601, 81)` and a spectrum has
shape `(601,)`.

## Reproduce the earlier CNN tests

The first two commands train three 2D CNNs and inspect their errors on the
same 700-geometry split. The optional comparisons add zero-order reflection
(`R0`), double the height loss weight or reduce the wavelength stride in
the first convolution. The last two commands evaluate TE models on other
splits, then test training set size and coordinate channels on seed 1.

```sh
python -m experiments.ridge.compare_models --method cnn
python -m experiments.ridge.analyze_errors --experiment reflection --experiment height-weight --experiment wavelength-resolution
python -m experiments.ridge.validate_te --seeds 1 2
python -m experiments.ridge.diagnose_te --seed 1
```

To expand training to 4,860 geometries, first run `validate_te` with seed 1
as above and ensure all 5,000 pairs are available. Run the following commands
in order. The first three keep the original 70 validation and 70 test
geometries. The last retrains the four-channel CNN on a fresh 4,000/500/500
split. The report gives results for both protocols separately.

```sh
python -m experiments.ridge.compare_expanded_te
python -m experiments.ridge.compare_expanded_polarizations
python -m experiments.ridge.compare_expanded_polarizations --four-channel-only
python -m experiments.ridge.compare_expanded_polarizations --fresh-split
```
