# Reading the geometry of a ridge grating from its transmission maps

A ridge grating of a-Si:H on glass is described by its period `P`, its ridge width `w` and its height `h`.
We measure its zero-order transmission against the wavelength (600 to 1200 nm) and the angle of incidence
(0 to 80°), in TE and TM. We train neural networks on simulations to recover the geometry from these two maps.

| File | Network | Answer |
|---|---|---|
| `mlp.py` | fully connected (MLP) | `P`, `w`, `h`, each with an error bar |
| `cnn.py` | convolutional along wavelength (1D CNN) | `P`, `w`, `h`, each with an error bar |
| `cnn.py --ensemble` | three wavelength CNNs | mean `P`, `w`, `h` and spread across the three models |
| `flow.py` | conditional normalizing flow | the whole probability distribution of `P`, `w`, `h`, the ridge index and the instrument |
| `mlp_dense.py` | forward MLP (the network replaces the solver) + inverse search | `P`, `w`, `h` fitted by matching predicted TE and TM maps to the input |

`helpers.py` holds what the four share: reading the simulations and the measurement, the train / validation / test
split, scaling the parameters, processing the maps (noise, blur, intensity errors, ...) and drawing the figures.

See the [experiment guide](experiments/README.md) for the supporting studies, their results and
instructions for checking the saved predictions without downloading the simulations.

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

Each command above trains its network (2 to 5 minutes, about 50 for `mlp_dense.py`, on one NVIDIA GeForce RTX 4070 Ti), tests it on simulations it has never seen, predicts the
measured sample, and writes the model in `models/` and a figure in `figures/`. Add `--epochs 10` for a quick try,
`--plain` (MLP, CNN) to train without the defects of a bench, `--training family`, `--no-instrument` or `--box broad` (flow).
The first run of `mlp.py` or `cnn.py` reads the available pairs in `Dataset/aSiH` and keeps the result in `cache/`.

`cnn.py` filters along wavelength using the TE and TM spectra at 41 angles as 82 input channels.
It writes `models/cnn1d.pt` and `figures/cnn1d_test.png`. Hugging Face holds `models/cnn1d.pt` (default
training), `models/cnn1d_plain.pt` (`--plain`) and `models/cnn1d_ensemble.pt` (`--ensemble`); the older
`models/cnn.pt` fits only the previous 2D CNN. The [CNN comparison](experiments/cnn_comparison/README.md)
also covers the angle CNN and explains how to complete the dataset if TE files are missing.
After adding missing simulations, remove the corresponding cache file before retraining.

```
.venv\Scripts\python.exe heldout_test.py
```

`heldout_test.py` checks how each method copes with a bench it was never trained for. It passes the simulated test
maps of the focused box through an unseen instrument (Lorentzian blur, angle and wavelength offsets, light lost as
cos(angle)^p, stray light, level error, noise), then once more with one defect at a time, and prints the mean error
of the dense MLP and of the flow for each case. `--seeds 0 1 2` repeats it over three trainings (the missing ones
are trained first), `--maps 50` is a quick try. Results in `figures/heldout_test.json`.

See the [dense MLP study](experiments/dense_mlp/README.md) for the archived checkpoints, inverse search
and separate tests of noise, blur, calibration and sampling.

### Optional CNN ensemble

```
.venv\Scripts\python.exe cnn.py --ensemble
.venv\Scripts\python.exe cnn.py --ensemble --load
```

The first command trains three CNNs on the same split and saves `models/cnn1d_ensemble.pt` and
`figures/cnn1d_ensemble_test.png`. The second repeats evaluation using the saved weights. Both commands
leave the single CNN unchanged. Add `--epochs 10` for a short run or `--plain` for lighter augmentation.
These options use separate filenames, so repeat the same flags with `--load`.

The three training runs use seeds 72, 71 and 73, with 64, 48 and 48 filters for 400, 250 and 350 epochs.
Each uses smooth L1 loss. We keep the weights with the lowest validation error in nm, convert each
prediction to period, width and height, then average those dimensions. The reported spread is the
population standard deviation across the three predictions. It measures disagreement and can be small
even when all three models make the same error.

For inference on new scans, load the checkpoint directly. `maps` is a float32 tensor of transmission
fractions with shape `[N, 2, 151, 41]` in TE/TM, wavelength and angle order.

```python
import torch
from cnn import load_ensemble

model = load_ensemble("models/cnn1d_ensemble.pt", device="cpu")
with torch.no_grad():
    dimensions_nm, spread_nm = model(maps.cpu())
```

## Folders

```
helpers.py  mlp.py  cnn.py  mlp_dense.py  flow.py  heldout_test.py
experiments/              model comparisons, sampling studies, robustness tests and saved results
tests/                    CPU tests for the main CNN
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
`cos_power`, `stray`, `lorentzian`. See its docstring.

## Results

Errors are mean absolute errors in nm on 500 (MLP, CNN, dense MLP) or 300 (flow) held-out simulated gratings.
The direct MLP and CNN rows use the [released checkpoints on matched simulations](experiments/cnn_comparison/README.md#released-mlp-and-cnns).
The dense MLP and flow rows each report one training run.

| | Test on simulations: `P` / `w` / `h` | Measured sample: `P`, `w`, `h` |
|---|---|---|
| `mlp.py` | 13.6 / 5.6 / 7.6 (14.9 / 6.4 / 8.9 with bench defects) | 355 ± 10, 166 ± 8, 457 ± 10 |
| `cnn.py` | 7.8 / 5.1 / 15.4 (8.7 / 5.7 / 17.4 with bench defects) | 352.5 ± 3.3, 192.2 ± 3.4, 466.6 ± 7.9 |
| `cnn.py --ensemble` | 7.0 / 3.9 / 11.6 (7.7 / 4.7 / 13.0 with bench defects) | 336.0, 183.7, 458.1 (spread 14.8, 3.7, 16.7) |
| `mlp_dense.py` | 1.8 / 0.4 / 0.7 (14.6 / 6.2 / 12.5 with bench defects) | 304, 200, 446 (no error bar) |
| `flow.py` | 2.6 / 1.7 / 4.2 | 302.5 [297.5, 307.1], 204.8 [200.1, 208.8], 458.2 [445.6, 466.9] |

The CNN checkpoints come from the runs of 15 December 2026 (RTX 4070 Ti). On 500 clean simulations,
the direct MLP, bench-trained CNN and CNN ensemble recovered all three dimensions within 20 nm on
376 (75.2%), 351 (70.2%) and 403 (80.6%) gratings. With the same bench draw (seed 7) these counts were
348 (69.6%), 325 (65.0%) and 392 (78.4%). The [wavelength coverage study](experiments/cnn_comparison/coverage/README.md)
tests how the accessible spectral range affects results on these same geometries.

An earlier run of the same code gave 373 of 500 (74.6%) for the single CNN, 398 of 500 (79.6%) for the
ensemble and 76 of 500 (15.2%) for the previous 2D checkpoint; averaging ten draws of bench effects (seeds 7
through 16) gave 76.6% for the ensemble and 70.2% for the single CNN.
With `--plain` the single CNN gives 8.2 / 4.8 / 12.3 nm on clean simulations, 30.1 / 23.0 / 64.8 nm with bench
effects and 391.4 ± 2.4, 185.8 ± 1.8, 434.6 ± 3.8 nm on the measured sample. Both CNNs miss the
electron-microscope period (301 nm) by many times their own error bar.

With `--plain` the MLP gives 14.0 / 5.4 / 12.8 nm on clean simulations, 35.4 / 22.7 / 34.4 nm with bench effects
and 431 ± 7, 153 ± 4, 428 ± 11 nm on the measured sample. This model is `models/mlp_plain.pt` on Hugging Face.
`mlp.py --plain` itself writes `models/mlp.pt`, so rename the default model first if you want to keep both.

The MLP, CNN and dense MLP use the broad range of `Dataset/` (`P` from 200 to 1000 nm) with a fixed index.
The flow uses the focused range (`P` from 250 to 400 nm) with the index unknown, so its errors cannot be
compared directly. The MLP and single CNN report one standard deviation. The flow reports a 95% interval.

The reference for the measured sample is a physical fit of the same maps (the solver adjusted by least squares):
`P` = 302, `w` = 199, `h` = 446 nm. Independent measurements agree with it: a top-view electron-microscope image
gives `P` = 301 nm and `w` between 200 and 215 nm, and ellipsometry of a flat film of the same material gives
`h` = 447 ± 5 nm.

Simulation accuracy alone does not establish performance on a real sample with an unknown index and
instrument effects. The MLP and CNN error bars omit variation between training runs. The dense MLP
fits the maps and gives no error bar. The flow treats index and instrument as unknowns and agrees
with the physical fit. Its result moves by a few nanometres between training runs (`--seed`).

### A bench the networks never saw

`heldout_test.py`, seed 0, 300 test maps of the focused box, mean |error| on `P` / `w` / `h` in nm:

| Test | `mlp_dense.py` | `flow.py` |
|---|---|---|
| clean (noise 0.01) | 3.0 / 3.7 / 9.9 | 2.2 / 1.8 / 4.4 |
| unseen instrument, all defects together | 67.0 / 37.5 / 67.0 | 3.6 / 2.5 / 6.0 |
| Lorentzian blur only | 2.9 / 3.6 / 9.8 | 2.4 / 1.9 / 4.6 |
| angle offset only | 3.2 / 3.6 / 9.9 | 2.3 / 1.8 / 4.2 |
| wavelength offset only | 3.0 / 3.7 / 10.0 | 2.2 / 1.7 / 4.2 |
| cos^p loss only | 10.0 / 5.5 / 19.6 | 2.3 / 1.8 / 4.7 |
| stray light only | 3.0 / 3.7 / 9.9 | 2.2 / 1.7 / 4.5 |
| level error only | 4.0 / 3.7 / 10.2 | 2.2 / 1.8 / 4.5 |

No single defect breaks the dense MLP (the worst, light lost at large angles, costs it 10 nm on `P`), but together
they do: its search explains the distorted map with another geometry. The flow, which learned to separate the
instrument from the grating, stays within 2 to 4 nm, and its 90 % intervals still hold the truth 82 to 95 % of the
time. On the measured sample the two agree (`P` 304 and 303 nm), so our bench is mild enough for both.

## Reproducing the report

Every table of the report comes from the commands below, run from this folder after the download. A new training
gives numbers within a few nanometres of the report, because the networks start from random weights and the bench
defects are drawn at random.

| Report | Command | Notes |
|---|---|---|
| Table I, CNN (ideal) | `cnn.py --plain` | or load `models/cnn1d_plain.pt` |
| Table I, CNN (fixed) | `cnn.py` | `models/cnn1d.pt` |
| Table I, 3 CNNs (fixed) | `cnn.py --ensemble` | `cnn.py --ensemble --load` reuses `models/cnn1d_ensemble.pt` |
| Table I, MLP (ideal) | `mlp.py --plain` | writes `models/mlp.pt`: rename the default model first; `models/mlp_plain.pt` on Hugging Face |
| Table I, MLP (fixed) | `mlp.py` | `models/mlp.pt` |
| Table I, dense MLP | `mlp_dense.py` | about 50 min of training; `models/mlp_dense.pt` |
| Table I, box centre | none | the centre of the broad box: `P` 600, `w` 300, `h` 650 nm |
| Table II, the four flows | `heldout_test.py --methods flow-ideal flow-fixed flow-family flow --seeds 0 1 2 --only clean held-out --out heldout_flows.json` | 11 trainings, about 25 min |
| Table II, dense MLP | `heldout_test.py --methods dense --seeds 0 1 2 --only clean held-out --out heldout_dense.json` | two extra trainings of about 50 min |
| Table III | the commands of Table I, plus `flow.py --seed 0`, `1` and `2` | `flow.py` prints the 95 % interval of each seed |

`flow.py --training ideal|fixed|family|infer` trains one variant of the flow alone. `ideal` adds detector noise
only, `fixed` adds the bench defects of `helpers.BENCH`, `family` draws a whole instrument (`helpers.INSTRUMENT`)
at every step and `infer` (the default) does the same while learning the instrument settings as six extra unknowns.

Running the Table II command on 18 December 2026 gave, averaged over three seeds (300 test maps, coverage of the
90 % interval on `P`, clean / held-out instrument):

| Flow training | Clean: `P` / `w` / `h` | Held-out instrument: `P` / `w` / `h` | Coverage on `P` | Measured sample |
|---|---|---|---|---|
| ideal | 3.2 / 2.6 / 6.8 | 30.5 / 21.8 / 45.3 | 0.86 / 0.40 | 373, 196, 497 |
| fixed | 2.2 / 1.7 / 4.2 | 3.8 / 3.1 / 8.2 | 0.89 / 0.74 | 305, 207, 457 |
| family | 2.4 / 1.7 / 4.1 | 3.0 / 2.1 / 4.8 | 0.88 / 0.83 | 305, 204, 458 |
| family + infer | 2.1 / 1.7 / 4.2 | 3.4 / 2.4 / 5.8 | 0.92 / 0.83 | 303, 202, 458 |

These match the report within a few nanometres and a few points of coverage. The largest difference is the
held-out coverage of the ideal flow, 0.40 here against 0.29 in the report: in both runs it collapses while the
family variants stay above 0.8, which is the result the report relies on.

Two statements of the report cannot be reproduced from this repository. The least-squares fit of the measured
sample (302, 199, 446 nm) calls the modal solver of the separate package `modal`, which is not published yet. The
comparison with the Cramér–Rao bound in the discussion comes from code that is not in this repository either.

## Generating simulations

```
.venv\Scripts\python.exe simulator\generate.py                               # Dataset/ (settings in simulator/config.py)
.venv\Scripts\python.exe simulator\generate_index_dataset.py 3000 --box=focused   # Dataset_index_focused/
```
