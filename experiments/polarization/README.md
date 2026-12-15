# Does measuring both polarizations help?

**Yes, even at a fixed number of readings.** A grating passes when its estimated period, ridge width and height are each within 20 nm of their simulated values. All results below are for zeroth-order transmission of simulated a-Si:H gratings.

| Test | TE only | TM only | TE + TM |
|---|---:|---:|---:|
| [Forward MLP and inverse search, 5,000 gratings](results/whole_forward.csv) | 4,025 (80.50%) | 3,696 (73.92%) | 4,636 (92.72%) |
| [Equal reading count, 400 gratings](results/equal_readings.csv) | 321 (80.25%) | 312 (78.00%) | 372 (93.00%) |
| [Direct MLP on coarse scans, 5,000 gratings](results/direct_polarizations.csv) | 134 (2.68%) | 344 (6.88%) | 637 (12.74%) |

The forward MLP predicts both transmissions from a candidate grating, wavelength and angle. For each split the same trained network serves all three comparisons. Only the available polarization channels enter reference selection, candidate scoring and refinement. The [inverse search](inverse.py) starts from four nearby training gratings and six candidates selected by scoring 16,384 geometries with the MLP. It refines the best estimate with Huber loss.

## Five-fold evaluation

Each [fold](../shared/cv_split.py) reserves 1,000 test gratings, 100 validation gratings and 3,900 training gratings. The forward model uses 6,000 updates and 301 wavelengths from 1,000 to 1,600 nm at 51 angles from 0° to 50°. Each polarization contributes 15,351 readings. Adding TM to TE turned 676 misses into passes and 65 passes into misses, a gain of 611. [Counts by fold and dimension](results/whole_polarization_gains.csv)

| Input | Period MAE | Width MAE | Height MAE |
|---|---:|---:|---:|
| TE | 13.41 nm | 6.15 nm | 8.09 nm |
| TM | 16.74 nm | 6.54 nm | 32.71 nm |
| TE + TM | 6.61 nm | 2.30 nm | 3.24 nm |

![Share of gratings meeting each dimension's tolerance for TE, TM and both polarizations](results/whole_measurement_guide.png)

The exploratory [direct MLP](direct.py) predicts geometry from 61 wavelengths over 500–1,700 nm and nine angles over 0–80°. It uses the same five folds, a single hidden layer of 32 units and validation-based stopping. Its paired input doubles the number of features. Different grids and inference procedures limit comparisons between the two models. The direct CSV also includes a separate historical 70-grating split. Only rows marked `whole` enter the table.

## Equal reading count

On a separate split of the same dataset, a forward MLP trained on 4,460 geometries was evaluated on 400 held-out gratings. A single polarization used 300 wavelengths, while paired scans used 150 per polarization. Both used 51 angles and **15,300 scalar readings** per grating. Paired scans gained 12.75 percentage points over TE and 15 points over TM. Equal reading counts need not imply equal acquisition times.

## Verify the archived predictions

Run from the repository root. Verification needs only NumPy, the included [geometry labels and splits](../shared/data/ids.npz) and the result CSVs. It checks held-out IDs, fold assignment, finite estimates and all nine pass counts above.

```sh
python -B -m experiments.polarization.verify
```

## Repeat the training and evaluation

Install the [project](../../README.md#install-and-get-the-data) and [experiment](../README.md) dependencies. The CNN comparison and polarization study use the same 5,000 pairs under `Dataset/aSiH/{TE,TM}`. See [the download instructions](../cnn_comparison/README.md#retrain-and-evaluate) if any TE files are missing. The polarization study draws a different grid from the same simulations. The [preparation script](prepare.py) checks the geometry order, axes and SHA-256 hashes against the [original dataset](https://huggingface.co/datasets/phdmustafayucel/rectangular_ridges/tree/b97d341ca60ad8731686161b962da9525164ec69) and writes `cache/polarization.npz`.

```sh
python -B -m experiments.polarization.prepare
python -B -m experiments.polarization.reproduce
python -B -m experiments.polarization.direct
python -B -m experiments.polarization.verify --replay
```

The [polarization trainer](model.py) fits the [dense MLP architecture](../dense_mlp/model.py) once for each of the five folds and once for the equal-reading split. The first run saves checkpoints under `runs/polarization/weights/`. Later runs reuse them. If all six checkpoints are already available from the original branch, pass `--weights PATH` to `reproduce` to read them from that directory. A CUDA GPU is recommended for the inverse search.

Reruns write predictions to `runs/polarization/`, keeping the [archived results](results) from `experiments/polarization-comparison` at `a78db5e` intact. Device and numerical differences can change individual predictions.
