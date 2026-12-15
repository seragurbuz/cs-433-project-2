# Measurement robustness of the direct CNN

On clean scans, the CNN ensemble recovered period, width and height within **±10 nm for 79.6% of 500 held-out gratings**. We changed one measurement condition at a time without retraining.

## Key findings

- **Pixel noise** had little effect. Success was 78.36% with independent Gaussian noise of one percentage point (σ = 0.01).
- **Shared gain variation** reduced success to 75.16% at 1% gain variation and 65.08% at 2%.
- **Calibration offsets** affected wavelength more than angle at the tested settings. Success was 74.6% with a +2 nm shift and 78.8% with a +0.5° shift.
- **Fewer measurements** caused the largest drop. Doubling wavelength spacing reduced success to 57.0%. Doubling angle spacing reduced it to 59.8%.
- **Spectral blur** improved success on these simulations, reaching 83.6% at 16 nm FWHM.

![CNN joint success at ±10 nm under six measurement sweeps](sweeps.png)

The ensemble averages three fold-1 CNNs (seeds 71, 72 and 73) without local correction or fitting. MAE is the mean absolute error across all three dimensions in nm.

## Independent noise and shared gain

| Perturbation | MAE (nm) | Within ±10 nm (%) | Within ±20 nm (%) |
|---|---:|---:|---:|
| Clean | 3.785 | 79.60 | 95.00 |
| Pixel σ = 0.001 | 3.789 ± 0.002 | 79.52 ± 0.11 | 95.12 ± 0.11 |
| Pixel σ = 0.005 | 3.836 ± 0.009 | 79.28 ± 0.18 | 95.08 ± 0.11 |
| Pixel σ = 0.010 | 3.981 ± 0.020 | 78.36 ± 0.59 | 95.20 ± 0.60 |
| Gain σ = 1% | 4.542 ± 0.054 | 75.16 ± 1.34 | 93.36 ± 0.33 |
| Gain σ = 2% | 5.992 ± 0.079 | 65.08 ± 0.61 | 88.80 ± 0.84 |

Each noisy row gives the mean and sample standard deviation over five draws (seeds 0–4) on the same 500 cases. This spread measures draw variability only. The additive noise is independent across both pixels and polarizations, in linear transmission units. Gain multiplies both maps of each grating by the same Gaussian factor with mean one. Patterns repeat across amplitudes within each family. No values are clipped. The two noise scales have different units and do not imply equal input error.

## Calibration offsets

| Offset | MAE (nm) | Within ±10 nm (%) | Within ±20 nm (%) |
|---|---:|---:|---:|
| −2 nm | 4.325 | 76.80 | 93.80 |
| −0.5 nm | 3.790 | 81.40 | 95.20 |
| +0.5 nm | 3.734 | 80.20 | 95.40 |
| +2 nm | 4.233 | 74.60 | 94.00 |
| −0.5° | 4.180 | 79.40 | 93.60 |
| −0.1° | 3.799 | 79.40 | 94.80 |
| +0.1° | 3.798 | 80.00 | 95.00 |
| +0.5° | 4.034 | 78.80 | 94.00 |

Both polarizations sample the same shifted coordinates. Positive offsets sample higher wavelengths or angles. We interpolate linearly on the native 2 nm × 1° grid before sampling the CNN inputs. Fractional shifts can also soften fine features. The CNN covers the full available range, so an out-of-range coordinate takes the nearest boundary value. As a sensitivity check, holding both endpoints fixed changed any ±10 nm result by at most 0.6 percentage points. See the `fixed_edges` rows in [the results](results.json).

## Sampling density and spectral resolution

| Change | Wavelengths × angles | MAE (nm) | Within ±10 nm (%) | Within ±20 nm (%) |
|---|---:|---:|---:|---:|
| Default 20 nm × 10° | 61 × 9 | 3.785 | 79.60 | 95.00 |
| 40 nm spacing | 31 × 9 | 6.628 | 57.00 | 83.40 |
| 80 nm spacing | 16 × 9 | 20.876 | 8.40 | 29.80 |
| 20° spacing | 61 × 5 | 5.885 | 59.80 | 89.40 |
| 40° spacing | 61 × 3 | 16.517 | 11.00 | 40.80 |
| 2 nm Gaussian FWHM | 61 × 9 | 3.754 | 79.80 | 95.20 |
| 4 nm Gaussian FWHM | 61 × 9 | 3.629 | 80.60 | 95.40 |
| 8 nm Gaussian FWHM | 61 × 9 | 3.460 | 83.40 | 96.20 |
| 16 nm Gaussian FWHM | 61 × 9 | 3.453 | 83.60 | 96.80 |

For sampling density we retain every second or fourth measurement on one axis, including both endpoints, and linearly interpolate from the retained values to the network's fixed shape. The results measure the cost of thinning and reconstruction for this frozen model. A CNN retrained on the smaller grid may behave differently.

For spectral resolution we convolve the native spectra along wavelength before selecting the usual CNN grid. We truncate the Gaussian at four standard deviations, rounded to the nearest sample, and renormalize the weights where the window crosses an endpoint. The 2 nm FWHM filter is only a discrete approximation at this native spacing. Moderate blur helped here. This observation alone does not establish that a lower-resolution instrument would improve accuracy.

## Comparison with the dense MLP

The [dense MLP experiment](../../dense_mlp/README.md) uses the same 500 test IDs in the same order. All belong to the CNN's first held-out fold. The CNN uses 500–1,700 nm and 0–80° at 20 nm and 10° spacing. The MLP uses 1,000–1,600 nm and 0–50° at 2 nm and 1° spacing. The training sets and inversion methods also differ. Compare changes from each model's own baseline. These results cannot isolate the effect of architecture.

The MLP can crop the calibration grid and use real margins for blur. The CNN needs the boundary handling described above. Applying the MLP's exact angle steps would retain every CNN input angle, so we reduced the CNN's own grid. Gain draws correspond by grating across both models. Pixel noise follows the same distribution on different grids.

## Reproduce

Follow the [data preparation instructions](../../shared/README.md) using the pinned full release. Keep the raw simulations for the native wavelengths and angles between the CNN samples. Run the [three CNN training commands](../README.md#reproduce-the-study) with `--folds 1` to train only the models used here. The evaluator checks the clean predictions against the mean of the three current `sparse_*/fold1/test.csv` files. This check allows up to 0.25 nm of numerical variation. Retraining can change the estimates relative to the published run.

To replace the saved tables and figure, run both commands from the repository root. To preserve the published files, run only the first command and append `--output runs/sparse_cnn/robustness`.

```sh
python -B -m experiments.sparse_cnn.robustness --source Dataset --device cuda
python -B -m experiments.sparse_cnn.plot_robustness
```

Alternatively pass `--native DIR` with paired float32 arrays named by four-digit geometry ID, shape (2, 601, 81) in TE, TM order. The evaluator verifies native content, sparse input fingerprints and the archived test order. Use `--staging DIR` to point at an existing pair of prepared sparse arrays. CPU inference is supported.

The saved CUDA run used PyTorch 2.11.0+cu130 and NumPy 2.4.2. Its clean predictions differed from the archived CNN predictions by at most 0.102 nm. The pass counts agreed at all four tolerances. Repeating the CUDA run reproduced every prediction. Across conditions, the CPU and CUDA means differed by at most 0.003 nm in MAE and 0.2 percentage points at ±10 and ±20 nm.

[Per-run metrics and standard deviations](results.json) include per-dimension errors and biases. [Predictions](predictions.npz) contain geometry IDs, true dimensions and all 50 prediction arrays. The [evaluation script](../robustness.py) writes both files. Run `python -m unittest experiments.sparse_cnn.test_robustness` to check the transformations against independent calculations and recompute scores from the saved predictions.
