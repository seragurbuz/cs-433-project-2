# Direct CNN prediction of grating dimensions

This branch contains the [wavelength and angle resolution experiments](cnn_sampling/README.md). A single CNN using 31 wavelengths and six angles recovered all three dimensions within 20 nm on **90.42% and 91.24%** of 5,000 held-out simulated gratings with the two training seeds. The experiment folder includes the sampling coordinates, predictions, figures, and comparisons at 5, 10, and 20 nm.

The CNN takes paired TE and TM transmission maps and predicts **period, ridge width and height in nanometers**. The three-network average recovered all three dimensions within ±20 nm for **4,786 of 5,000 held-out simulated gratings (95.72%)**. Each geometry was tested in one of five folds.

## Run a prediction

From the repository root, use Python 3.14 and the saved weights. The example and CNN work on CPU without downloading the training set.

```sh
python -m pip install -r requirements.txt
python -m direct_image.predict direct_image/example.npz
```

The example contains two numerical transmission arrays from a fold 1 test grating. Expected output is approximately `[467.85, 272.47, 954.08]` nm. The true dimensions are `[468, 275, 953]` nm. For another sample, supply an NPZ containing `TE` and `TM` zeroth-order transmission fractions with wavelength first. See [input grids and fold selection](direct_image/README.md#use-the-trained-models).

## Results

| Direct predictor | Within ±20 nm on all dimensions | Mean absolute error |
|---|---:|---:|
| Original CNN | 42.58% | 14.66 nm |
| Higher-capacity single CNN, seed 72 | 95.02% | 3.99 nm |
| Three-CNN average | 95.72% | 3.63 nm |
| CNN average with limited local correction | 97.14% | 2.79 nm |

The last variant also uses labeled training scans. Its correction was chosen after inspecting failures and needs independent validation. The table covers clean simulations.

### Measurement robustness

On the same 500 held-out gratings used by the dense MLP, the CNN ensemble recovered all three dimensions within ±10 nm in **79.6%** of clean cases. Independent pixel noise (σ = 0.01) barely changed this rate (78.36%), while 2% shared gain variation reduced it to 65.08%. Doubling wavelength spacing caused a larger drop to 57.0%. See the [five experiment summaries and detailed results](direct_image/robustness/README.md#key-findings).

## Reproduce and inspect

* [Training, prediction and evaluation](direct_image/README.md) covers the 15 checkpoints, one per fold and training configuration. Each fold trains on 3,900 geometries, validates on 100 and tests on 1,000.
* [Ablation study](direct_image/ablation/README.md) explains the effects of network width, output layers, activation, training length and other settings. The saved fold predictions support rescoring without retraining.
* [Dataset preparation](expanded_study/README.md) describes the full paired release needed for retraining and optional [local regression](direct_image/local/README.md). The small sample already on the main branch covers only part of the dataset.
* [Baseline predictions](matched_best_study/README.md) give the earlier comparison on the same grating splits.
