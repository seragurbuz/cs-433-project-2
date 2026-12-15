# Five-fold splits and paired simulation maps

The [sparse-grid CNN](../sparse_cnn/README.md), [resolution](../resolution/README.md) and
[noise augmentation](../noise_augmentation/README.md) studies use the same input arrays.
The [polarization study](../polarization/README.md) also uses these geometry IDs and folds.
Its own preparation command extracts both dense and sparse scans.
The [residual CNN](residual_cnn.py) supplies the same encoder, regression head and geometry
transforms to the sparse-grid and CNN architecture studies. The studies retain different
inputs, training settings and evaluation splits.

## Inputs

Use the [main setup](../../README.md#install-and-get-the-data) and check that
`Dataset/aSiH/TE/` and `Dataset/aSiH/TM/` each have 5,000 simulated gratings and a
`geometries.csv` manifest. See [the complete data instructions](../cnn_comparison/README.md#retrain-and-evaluate)
if any TE files are missing.

From the repository root run the following command once.

```sh
python -m experiments.shared.prepare --source Dataset
```

If the original `sparse_TE.npy` and `sparse_TM.npy` arrays are available, use
`python -m experiments.shared.prepare --staging path/to/staging` instead.
Both routes verify the SHA-256 fingerprints of the geometry and transmission arrays.

## What preparation does

[prepare.py](prepare.py) matches TE and TM by period, width and height in the order recorded
in [ids.npz](data/ids.npz). It checks material, polarization, axes and diffraction orders, then
selects the zeroth order at every tenth wavelength and angle. Each polarization contains
61 wavelengths from 500 to 1,700 nm and nine angles from 0 to 80 degrees.

The generated arrays go in `experiments/shared/data/staging/` and `experiments/shared/data/arrays.npz`.
[cv_split.py](cv_split.py) assigns 3,900 training, 100 validation and 1,000 test geometries per fold.
Every geometry serves as a test case once. The main CNN uses a separate 500-case test split on the same simulation release.
