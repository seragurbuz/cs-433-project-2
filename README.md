# Reading the geometry of a ridge grating from its transmission maps

A ridge grating of a-Si:H on glass is described by its period `P`, its ridge width `w` and its height `h`.
We measure its zero-order transmission against the wavelength (600 to 1200 nm) and the angle of incidence
(0 to 80°), in TE and TM. We train neural networks on simulations to recover the geometry from these two maps.

| File | Network | Answer |
|---|---|---|
| `mlp.py` | fully connected (MLP) | `P`, `w`, `h`, each with an error bar |
| `cnn.py` | convolutional along wavelength (1D CNN) | `P`, `w`, `h`, each with an error bar |
| `flow.py` | conditional normalizing flow | the whole probability distribution of `P`, `w`, `h`, the ridge index and the instrument |
| `mlp_dense.py` | forward MLP (the network replaces the solver) + inverse search | `P`, `w`, `h` fitted by matching predicted TE and TM maps to the input |

`helpers.py` holds what the four share: reading the simulations and the measurement, the train / validation / test
split, scaling the parameters, processing the maps (noise, blur, intensity errors, ...) and drawing the figures.

## Install and get the data

```
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\hf.exe download phdmustafayucel/ridge-grating-transmission --repo-type dataset --local-dir .
```

The simulations (`Dataset/`, `Dataset_index*/`, about 10 GB) and the trained networks (`models/`) are on
Hugging Face: [phdmustafayucel/ridge-grating-transmission](https://huggingface.co/datasets/phdmustafayucel/ridge-grating-transmission).
Run the download from this folder: they land where the scripts expect them. The measured sample is in this
repository (`measured_data/`).

## Run

```
.venv\Scripts\python.exe mlp.py
.venv\Scripts\python.exe cnn.py
.venv\Scripts\python.exe mlp_dense.py
.venv\Scripts\python.exe flow.py
```

Each command above trains its network (2 to 5 minutes on a GPU; about 50 minutes for `mlp_dense.py`), tests it on simulations it has never seen, predicts the
measured sample, and writes the model in `models/` and a figure in `figures/`. Add `--epochs 10` for a quick try,
`--plain` (MLP, CNN) to train without the defects of a bench, `--no-instrument` or `--box broad` (flow).
The first run of `mlp.py` or `cnn.py` reads the 10 000 files of `Dataset/aSiH` once and keeps the result in `cache/`.

`cnn.py` filters along wavelength using the TE and TM spectra at 41 angles as 82 input channels.
It writes `models/cnn1d.pt` and `figures/cnn1d_test.png`. The downloaded `models/cnn.pt` fits only the
previous 2D CNN. The [cnn-comparison branch](https://github.com/seragurbuz/cs-433-project-2/tree/cnn-comparison)
also covers the angle CNN and explains how to complete the dataset if TE files are missing.

`mlp_dense.py` follows the forward-MLP method of S. S. Gürbüz (branch `feature/forward-mlp`, which also holds
its full-band version and its noise, calibration, resolution and blur studies), rewritten on `helpers.py`.

## Folders

```
helpers.py  mlp.py  cnn.py  mlp_dense.py  flow.py
measured_data/TE, TM      the measured sample, in the format of the simulations
simulator/                the solver that made the simulations
Dataset/aSiH/TE, TM       5000 simulated gratings, tabulated index (used by mlp.py and cnn.py)       } downloaded
Dataset_index_focused/    3000 simulated gratings around the design, index sampled too (flow.py)   } from
Dataset_index*/           the same with other ranges: broad, medium, narrow (flow.py --box ...)    } Hugging Face
models/                   trained networks; figures/ and cache/ are written by the scripts
```

The simulator calls an exact modal solver (Bloch modes, Rytov relation) from the separate package `modal`, which
is not published yet. It is only needed to compute new simulations: training and prediction use the downloaded
data. With the `modal` project next to this folder, install it with
`.venv\Scripts\python.exe -m pip install -e ..\modal --no-build-isolation --no-deps`.

## Data format

One folder per material and polarization: `info.json` (grids, orders), `geometries.csv` (one line per grating:
`P`, `w`, `h`, file name) and one `.npz` file per grating. `measured_data/TE` and `measured_data/TM` follow the
same format, with a single file each:

```python
import helpers
g = helpers.load_geometry("measured_data/TE")     # or "Dataset/aSiH/TE", index=42
g["T"]                                            # [wavelength, angle]; NaN where there was no signal
g["wavelengths"], g["angles"]                     # 600 points (one per nm), 81 angles (one per degree)
measured = helpers.load_measurement()             # [2 (TE, TM), 151, 41]: on the grid of the simulations
```

`geometry` holds the design values (300, 200, 490 nm) for the measurement: its real dimensions are what the
networks estimate.

## Processing maps

One function does everything a bench does to an ideal map:

```python
helpers.process_maps(maps, noise=0.01)                               # detector noise
helpers.process_maps(maps, blur_angle=1.5, blur_wavelength=(0, 10))  # a number: fixed; a pair: drawn per map
helpers.process_maps(maps, **helpers.BENCH)                          # ready-made: PLAIN, BENCH, INSTRUMENT
```

Settings: `noise`, `level`, `shape`, `blur_angle`, `blur_wavelength`, `shift_angle`, `shift_wavelength`, `drop`,
`stray`, `lorentzian`. See its docstring.

## Results

Each row reports one default training run. Errors are mean absolute errors in nm on 500 (MLP,
CNN, dense MLP) or 300 (flow) held-out simulated gratings.

| | Test on simulations: `P` / `w` / `h` | Measured sample: `P`, `w`, `h` |
|---|---|---|
| `mlp.py` | 13.6 / 5.6 / 7.6 | 355 ± 10, 166 ± 8, 457 ± 10 |
| `cnn.py` | 7.0 / 4.8 / 14.7 | Printed locally by `cnn.py` |
| `mlp_dense.py` | 1.8 / 0.4 / 0.7 (14.6 / 6.2 / 12.5 with bench defects) | 304, 200, 446 (no error bar) |
| `flow.py` | 2.6 / 1.7 / 4.2 | 302.5 [297.5, 307.1], 204.8 [200.1, 208.8], 458.2 [445.6, 466.9] |

The 1D CNN recovered all three dimensions within 20 nm on 373 of 500 clean simulations (74.6%).
The previous 2D checkpoint reached 76 of 500 (15.2%) on the same split.

The MLP, CNN and dense MLP use the broad range of `Dataset/` (`P` from 200 to 1000 nm) with a fixed index.
The flow uses the focused range (`P` from 250 to 400 nm) with the index unknown, so its errors cannot be
compared directly. The MLP and CNN report one standard deviation. The flow reports a 95% interval.

The reference for the measured sample is a physical fit of the same maps (the solver adjusted by least squares):
`P` = 302, `w` = 199, `h` = 446 nm; the lithography fixes `P` near 300 nm. No electron-microscope measurement of
the sample exists yet.

Simulation accuracy alone does not establish performance on a real sample with an unknown index and
instrument effects. The MLP and CNN error bars omit variation between training runs. The dense MLP
fits the maps and gives no error bar. The flow treats index and instrument as unknowns and agrees
with the physical fit. Its result moves by a few nanometres between training runs (`--seed`).

## Generating simulations

```
.venv\Scripts\python.exe simulator\generate.py                               # Dataset/ (settings in simulator/config.py)
.venv\Scripts\python.exe simulator\generate_index_dataset.py 3000 --box=focused   # Dataset_index_focused/
```
