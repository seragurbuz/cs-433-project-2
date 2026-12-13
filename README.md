# Reading the geometry of a ridge grating from its transmission maps

## Branch experiment · CNN noise augmentation

The [noise augmentation study](cnn_robustness/README.md) compares training strategies on 5,000 simulated gratings. With a simulated two-interface loss and 1 percentage point of Gaussian noise, the fraction of gratings with all three errors within 20 nm rose from 6.65% to 94.50% after mixed augmentation. On clean scans it rose from 93.32% to 94.70%.

This experiment uses the earlier 61 × 9 residual CNN. Its [saved predictions and checkpoints](cnn_robustness/README.md#files-and-use) can be checked on CPU. The models below use a different grid and dataset.

## Main project

A ridge grating of a-Si:H on glass is described by its period `P`, its ridge width `w` and its height `h`.
We measure its zero-order transmission against the wavelength (600 to 1200 nm) and the angle of incidence
(0 to 80°), in TE and TM. Three neural networks, trained on simulations, read the geometry from these two maps.

| File | Network | Answer |
|---|---|---|
| `mlp.py` | fully connected (MLP) | `P`, `w`, `h`, each with an error bar |
| `cnn.py` | convolutional (CNN) | `P`, `w`, `h`, each with an error bar |
| `flow.py` | conditional normalizing flow | the whole probability distribution of `P`, `w`, `h`, the ridge index and the instrument |

`helpers.py` holds what the three share: reading the simulations and the measurement, scaling the parameters,
processing the maps (noise, blur, intensity errors, ...) and drawing the figures.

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
.venv\Scripts\python.exe flow.py
```

Each script trains its network (2 to 5 minutes on a GPU), tests it on simulations it has never seen, predicts the
measured sample, and writes the model in `models/` and a figure in `figures/`. Add `--epochs 10` for a quick try,
`--plain` (MLP, CNN) to train without the defects of a bench, `--no-instrument` or `--box broad` (flow).
The first run of `mlp.py` or `cnn.py` reads the 10 000 files of `Dataset/aSiH` once and keeps the result in `cache/`.

## Folders

```
helpers.py  mlp.py  cnn.py  flow.py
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

One training of each script (default settings, 11 December 2026). Errors are mean absolute errors on 500 (MLP,
CNN) or 300 (flow) simulated gratings never seen in training; they are in nm.

| | Test on simulations: `P` / `w` / `h` | Measured sample: `P`, `w`, `h` |
|---|---|---|
| `mlp.py` | 13.6 / 5.6 / 7.6 | 355 ± 10, 166 ± 8, 457 ± 10 |
| `cnn.py` | 22.7 / 13.7 / 32.1 | 341 ± 12, 189 ± 11, 457 ± 46 |
| `flow.py` | 2.6 / 1.7 / 4.2 | 302.5 [297.5, 307.1], 204.8 [200.1, 208.8], 458.2 [445.6, 466.9] |

The MLP and the CNN are trained on the broad range of `Dataset/` (`P` from 200 to 1000 nm) with a fixed index; the
flow on the focused range (`P` from 250 to 400 nm) with the index unknown. Their test errors are therefore not
directly comparable. For the MLP and the CNN the ± is one standard deviation; for the flow the brackets are the
95 % interval.

The reference for the measured sample is a physical fit of the same maps (the solver adjusted by least squares):
`P` = 302, `w` = 199, `h` = 446 nm; the lithography fixes `P` near 300 nm. No electron-microscope measurement of
the sample exists yet.

The MLP and the CNN are accurate on simulations and unreliable on the real sample: it differs from their training
data (unknown index, instrument effects). Their answer for `P` also moves by tens of nanometres from one training
to the next (the CNN gave 341 nm here and 310 nm in another run), which their error bars do not show. The flow treats both as unknowns and agrees with the fit. Its result moves by
a few nanometres from one training to the next (`--seed`).

## Generating simulations

```
.venv\Scripts\python.exe simulator\generate.py                               # Dataset/ (settings in simulator/config.py)
.venv\Scripts\python.exe simulator\generate_index_dataset.py 3000 --box=focused   # Dataset_index_focused/
```
