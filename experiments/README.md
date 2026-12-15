# Grating parameter prediction experiments

The [main models](../README.md) estimate period, ridge width and height from transmission maps.
These studies explain the model choices and test how much information the measurements need to contain.
Start with the **CNN comparison** for the evidence behind the wavelength CNN in `cnn.py`.

## What each study found

A grating passes at 20 nm when **all three dimensions** are within 20 nm of their simulated values.
MAE is mean absolute error. Each row uses its own grid and evaluation split.

| Study | Question | Result on held-out simulations |
|---|---|---|
| [CNN comparison](cnn_comparison/README.md) | Which direction should the filters move on the main 151 × 41 grid? | Of 500 gratings, 366 passed with wavelength filters, 263 with angle filters and 76 with 2D filters. Averaging three wavelength CNNs raised the pass rate to 80.6%. |
| [Released MLP and CNNs](cnn_comparison/README.md#released-mlp-and-cnns) | How do the published models compare on the same distorted maps? | On the same 500 test gratings with bench seed 7, 348 passed with the MLP, 325 with the bench-trained CNN and 392 with the ensemble. |
| [Wavelength coverage](cnn_comparison/coverage/README.md) | How much do spectral range and sampling density matter? | On 500 clean test gratings, narrowing the wavelength range reduced recovery from 95.6% to 76.0%. Denser sampling of the narrow range gave 76.6%. |
| [Dense MLP](dense_mlp/README.md) | Can a network predict transmission well enough to fit the geometry by search? | The epoch-100 checkpoint and inverse search recovered 496 of 500 gratings on a 301 × 51 grid. In a separate [full-band evaluation](dense_mlp/README.md#full-band-results), 498 of 500 passed at **10 nm**, with 0.610 nm MAE. |
| [Kernel ridge regression](ridge/README.md) | How well does a simpler spectral similarity model work? | On 70 test gratings, the paired model's MAEs were 34.54, 27.05 and 90.76 nm for period, width and height. |
| [Polarization](polarization/README.md) | Does using both TE and TM help at a fixed reading count? | On the 400-grating control, the forward MLP and search passed 93.00% with both polarizations, 80.25% with TE and 78.00% with TM. |
| [Sparse-grid CNN](sparse_cnn/README.md) | How well can a residual CNN recover geometry over a wider spectral range? | The strongest single CNN reached 95.02% on 5,000 gratings. The three-model average reached 95.72%. |
| [Resolution](resolution/README.md) | How few wavelengths and angles still give 90% accuracy? | With 31 wavelengths and six selected angles, the two seeds passed 90.42% and 91.24%. This was the smallest tested layout to pass both. |
| [Noise augmentation](noise_augmentation/README.md) | Can training on optical losses and detector noise improve robustness? | With two simulated extra interfaces and 1% Gaussian noise, the default CNN passed 6.65% and the mixed-augmentation CNN passed 94.50%. |

The last three studies share [five geometry folds](shared/README.md) and a 61 × 9 reference grid
covering 500–1,700 nm. The main CNN uses 600–1,200 nm and one test split. The difference in
pass rates mixes the effects of wavelength coverage, sampling, training and evaluation.
The simulation studies alone cannot establish accuracy on a fabricated chip.

### Comparing studies

- Match gratings by **period, width and height**. IDs are row numbers within each study.
  The CNN comparison and dense MLP each test 500 gratings, with just 45 geometries in common.
  Looking up the CNN IDs directly in the five-fold table would mismatch 429 of 500 rows.
- The resolution and noise studies reuse six clean seed-71 runs. Count each run once when
  reporting evidence. The added perturbations, placements and second seed answer separate questions.
- The main CNN results and the [archived architecture comparison](cnn_comparison/README.md)
  come from separate training runs. Use the archived numbers when comparing the three filter directions.
- The wavelength coverage control uses three new fits per grid with detector noise during training.
  The three grids share the same 500 test geometries as the other CNN comparisons. The wide-band
  95.6% here and the five-fold 95.72% in the sparse-grid study come from different splits.

For more detail, see the [architecture ablations](sparse_cnn/ablation/README.md),
[calibration and resolution sweeps](sparse_cnn/robustness/README.md),
[angle placement study](resolution/placements/README.md) and
[5 and 10 nm training objectives](resolution/strict_training/README.md).

## Check the saved results

Run all commands from the repository root, in the same Python environment as the main models.
The experiment requirements include the main dependencies.

```sh
python -m pip install -r experiments/requirements.txt
python -m experiments.verify
python -m unittest experiments.sparse_cnn.test_robustness experiments.sparse_cnn.ablation.test_archive
```

The first check recomputes scores from the saved predictions for six studies, including all
33 [CNN ablation configurations](sparse_cnn/ablation/README.md). The unit tests check
the simulated distortions, saved scores and handling of incomplete runs.
Both run on CPU without a dataset download.
The [ridge report](ridge/ridge_grating_inverse_model_report.pdf) has a separate reproduction command
that reads the first 700 paired simulations.

To test the main CNN and its ensemble, run `python -m unittest discover -s tests`.

## Run experiments again

1. Follow the [main setup](../README.md#install-and-get-the-data). The studies use the same
   `Dataset/aSiH/TE` and `Dataset/aSiH/TM` directories. If TE files are missing, follow the
   [instructions for completing the dataset](cnn_comparison/README.md#retrain-and-evaluate).
2. For the sparse-grid CNN, resolution or noise studies, run
   `python -m experiments.shared.prepare --source Dataset` once. The dense MLP and polarization
   experiments provide their own preparation commands for different grids.
3. Use the linked guide for training and evaluation. Some training jobs require CUDA.
   The dense MLP includes the two original checkpoints. The CNN and polarization studies include
   saved predictions and summary tables. Their training commands regenerate fold checkpoints locally.
   The ablation scorer separates new results from the archive. Other scoring and plotting scripts
   can replace their reference tables and figures.

## Source branches

| Study | Source revision |
|---|---|
| CNN comparison | `cnn-comparison` (`92b3339`) |
| Dense MLP | `experiments/dense-mlp` (`09ea6de`), with the original `dense-mlp` results (`5e60f6d`) |
| Kernel ridge regression | `experiments/ridge-inverse-model` (`73a37bc`) |
| Polarization | `experiments/polarization-comparison` (`a78db5e`) |
| Sparse-grid CNN | `cnn-increased-capacity` (`d32847a`), with the tolerance-aware trainer from `resolution-experiment` |
| Resolution | `resolution-experiment` (`6efa827`) |
| Noise augmentation | `experiments/noise-augmentation` (`e046512`) |

The older `integration` (`413061b`) and `feature/forward-mlp` (`54c8205`) work is represented
by the shared CNN and the full-band dense MLP. The commands above run from this checkout.

For exact checkpoint replay, the original revisions retain 15 sparse CNN, 65 resolution,
45 noise and six polarization checkpoints. Retraining can give slightly different predictions.
The offline checks use the original saved predictions and require none of these 131 weights.
