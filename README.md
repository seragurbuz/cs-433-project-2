# cs-433-project-2

This project estimates the period `P`, width `w`, and height `h` of an a-Si:H ridge grating in nanometers from its **zero-order transmission** (`T0`).

## 1. Plot an optical response

Run these commands from the repository root.

```powershell
python -m pip install -r requirements.txt
python plot_spectrum.py --index 0 --angle 0 --output artifacts/te_spectrum.png
```

The left plot shows `T0` as a function of wavelength at the selected incidence angle. The color map on the right shows all incidence angles. The dashed line marks the angle used for the curve on the left. Omit `--output` to open the figure in a window.

## 2. Train and evaluate the inverse model

```powershell
python inverse_model.py train --model artifacts/te_map.npz
python inverse_model.py train --angle 0 --model artifacts/te_angle0.npz
```

The first command trains on the full wavelength-by-angle map. The second trains on the spectrum at 0° only. Both use the same default seed to split the geometries into 80% training, 10% validation, and 10% test. The model uses RBF kernel ridge regression to predict `P`, `w`, and `h` from similarities to the training spectra. Hyperparameters are selected on the validation set. Each command reports the test mean absolute error (MAE, in nm) for each dimension, along with the error from using the nearest training spectrum as a baseline. Lower MAE is better.

## 3. Predict geometry from a new spectrum

```powershell
python inverse_model.py predict Dataset/aSiH/TE/aSiH_TE_g0115_P259_w90_h732.npz --model artifacts/te_map.npz
```

The command extracts `T0` from the simulation `.npz` file. With the local dataset and default seed, `g0115` is the first test geometry. If you change the data or seed, use the `First held-out geometry index` in the training output to find the corresponding `gXXXX` file. You can also pass a prepared `.npy` file to `predict`. On the local TE grid, a full map has shape `(601, 81)` and a single-angle spectrum has shape `(601,)`. Supply the values as linear power ratios, using the model's polarization and wavelength and angle ordering.

## Compare TE and TM models

With the full dataset under `artifacts/rectangular_ridges`, you can compare TE, TM, and TE+TM on the same geometry split. The script matches examples by `(P, w, h)`. The kernel experiment also evaluates the nearest-spectrum baseline. Install PyTorch to run the CNN experiment.

```powershell
python compare_models.py --method kernel
python -m pip install torch
python compare_models.py --method cnn
```

Reports and CNN weights are saved under `artifacts/comparison/`. The JSON reports give the MAE, median absolute error, and percentage of predictions within `--tolerance` for each dimension, in `P, w, h` order. The default tolerance is 25 nm. The CNN uses the checkpoint from the epoch with the lowest validation error.

### Analyze errors by geometry

```powershell
python analyze_errors.py --output artifacts/error_analysis/baseline
python analyze_errors.py --experiment reflection --experiment height-weight
python analyze_errors.py --experiment wavelength-resolution --output artifacts/error_analysis/resolution
```

The first command generates test predictions from the saved CNNs. The second adds two controlled experiments on the same test geometries. One adds zero-order reflection (`R0`) to TE transmission. The other keeps the transmission input and doubles the weight of the height error in the training loss. `predictions.csv` contains the true and predicted dimensions for each example. `signed_errors.png` plots the prediction minus the true value. `metrics.json` reports MAE and bias for four test groups per dimension, sorted by true dimension. It also counts test examples with all three predictions within ±10, ±25, and ±50 nm.

The third command reduces the wavelength stride in the TE transmission model's first convolution from 2 to 1. This samples the map more densely in the first layer while keeping the same number of trainable parameters and the same subsequent pooling layers.

### Evaluate TE models across geometry splits

```powershell
python validate_te.py --seeds 1 2
```

For each seed, the TE `T0` and TE `T0+R0` models train on the same geometry split. The script also evaluates the equally weighted average of their direct predictions. The per-seed JSON reports under `artifacts/te_validation/` contain the test geometries, predictions, and tolerance results.

### Measure the learning curve and test coordinate channels

```powershell
python diagnose_te.py --seed 1
```

The command uses the full-training-set transmission predictions that `validate_te.py` saved for the same seed as a reference. It trains two models on nested subsets of 25% and 50% of the training geometries. It also trains a model on the full training set with wavelength, incidence angle, and reciprocal-wavelength coordinate channels. The validation and test geometries stay fixed. The CSV files under `artifacts/te_diagnostics/` record the optical and geometric differences between each test example and the training example with the most similar optical response. `results.json` contains MAE and tolerance results.

### Retrain with the expanded dataset

```powershell
python compare_expanded_te.py
```

This command keeps the validation and test geometries from the original `seed1` run and adds the new simulations to the training set. It verifies the comparison by reproducing the original test predictions from the saved checkpoints. Results for TE `T0`, TE `T0+R0`, and their averaged predictions are saved to `artifacts/expanded_te/results.json`.

To compare polarizations on the expanded dataset, run the following command after the expanded TE experiment.

```powershell
python compare_expanded_polarizations.py
```

This reuses the expanded TE `T0` model and its geometry split. It trains a TM-only CNN and a two-channel TE+TM CNN using `T0`, then also evaluates the average of the separate TE and TM predictions. Checkpoints and per-geometry results are saved under `artifacts/expanded_polarizations/`.

To extend the saved comparison with a CNN using TE and TM transmission and reflection, run:

```powershell
python compare_expanded_polarizations.py --four-channel-only
```

The four input channels are TE `T0`, TE `R0`, TM `T0`, and TM `R0`. The command adds this model to the same results file after checking the saved geometry split and training budget.

To retrain the four-channel model on a fresh 80/10/10 split of the expanded dataset, run:

```powershell
python compare_expanded_polarizations.py --fresh-split
```

For 5,000 geometries this yields 4,000 training, 500 validation, and 500 test examples. The checkpoint and results are saved separately under `artifacts/expanded_polarizations_fresh/`.

After comparing models on clean data, we can add controlled measurement noise to the maps for the same test geometries and measure how the errors change. Separate simulations can test whether another material can reproduce the optical response of a-Si:H.
