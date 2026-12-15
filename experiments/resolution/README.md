# How many wavelengths and angles does the grating CNN need?

The target is to recover period, ridge width and height within 20 nm simultaneously on at least 4,500 of 5,000 held-out simulated gratings. For each grid we count both polarizations, so the number of scalar transmission readings is twice the number of wavelength–angle pairs.

The smallest layout that passed for both seeds used **31 wavelengths × 6 angles**. It measured 500–1,700 nm in 40 nm steps at **0°, 10°, 30°, 40°, 50°, and 70°**. Its 372 TE + TM readings per grating gave **90.42% and 91.24%** joint accuracy for seeds 71 and 137. No cheaper tested layout passed both seeds. [Placement study and smaller grids](placements/README.md)

| Experiment | What varies | Where to look |
|---|---|---|
| Sampling density | 97 near-uniform grids | [Scores](results.json) · [Resolution, accuracy and mean error](resolution_accuracy_error.png) |
| Wavelength and angle placement | 31 alternative layouts, both seeds | [Coordinates, results and comparisons](placements/README.md) |
| Stricter tolerances | Rescore original predictions at 5, 10 and 20 nm | [Pass counts](tolerance_results.json) · [Tolerance curves](tolerance_accuracy.png) · [Seed 71 resolution figure](strict_training/original_resolution_at_tolerances_seed71.png) |
| Tolerance-specific training | Retrain seven grids for 5 and 10 nm | [Training comparison and results](strict_training/README.md) |

## Inspect the saved predictions

The [prediction bundle](held_out_predictions.npz) contains the original per-grating, out-of-fold predictions from 164 vanilla layout/seed combinations and 28 tolerance-specific combinations. Each prediction array contains 5,000 rows in geometry-ID order and three columns in nm (period, ridge width, height). The archive includes the matching truth, fold numbers and geometry IDs.

From the repository root, validate the saved predictions against the reports, then render the latest seed-71 figure. The first command uses NumPy. The second also requires Matplotlib.

```sh
python -B -m experiments.resolution.predictions
python -B -m experiments.resolution.strict_training.plot_original_resolution --seed-71-only
```

For example, read `vanilla__w31_a6_mid__s71` for the selected grid or `t10__uniform_61x9__s137` for the 10 nm model on the full grid. Open the NPZ with `numpy.load(..., allow_pickle=False)`. The archive includes the original predictions and CPU replay reports. Training generates fold checkpoints locally.

## Smallest passing near-uniform grid

The primary CNN passed on **4,511 of 5,000 gratings (90.22%)** with **31 wavelengths and seven angles**, the smallest reading count among 97 tested layouts. This uses 434 readings, **60.5% fewer** than the full 61-by-9 grid's 1,098. Use 500–1,700 nm in 40 nm steps and incidence angles **0°, 10°, 30°, 40°, 50°, 70° and 80°**, with TE and TM at each pair.

The five fold counts were 900, 900, 899, 912 and 900 out of 1,000. Mean absolute errors in period, width and height were 6.03, 3.46 and 7.79 nm. Keeping the same wavelengths but taking six angles produced 4,495 passes (89.90%). Independently loading the 31-by-7 checkpoints on CPU and reconstructing the grid from the raw maps yielded 4,506 passes (90.12%). The maximum prediction difference from the saved GPU scores was 0.27 nm. [CPU replay](replay_w31_a7_s71.json)

With the second training seed, **31 by 7 passed on 4,548/5,000 (90.96%)**. The five fold counts were 901, 901, 920, 918 and 908. Its independent CPU replay gave 4,549/5,000 (90.98%). The 31-by-6 grid also crossed 90% with the second seed, which shows how a few gratings can move a grid across the cutoff. [Second CPU replay](replay_w31_a7_s137.json)

| Grid | TE + TM readings | Primary seed | Second seed | Interpretation |
|---|---:|---:|---:|---|
| 31 wavelengths × 6 angles | 372 | 89.90% | 90.60% | Cleared the cutoff with one of two initializations |
| **31 × 7** | **434** | **90.22%** | **90.96%** | Fewest readings among the 97 layouts to pass the primary test, also passed on repetition |
| 58 × 4 | 464 | 90.40% | — | Fewest angles among primary passes, at the lowest passing wavelength count for four angles |
| 30 × 8 | 480 | 90.32% | — | Fewest wavelengths among primary passes, at the lowest passing angle count for 30 wavelengths |
| **61 × 4** | **488** | **90.88%** | **92.30%** | Cheapest grid with every primary fold at or above 90%, also passed in every second-seed fold |
| 61 × 9 | 1,098 | 93.32% | 93.60% | Full-grid reference |

The primary 31-by-7 pass rate has a per-grid 95% Wilson interval of **89.37–91.01%**. For 61 by 4 it is **90.05–91.65%**. The four-angle choice measures **0°, 30°, 50°, 80°**, with 61 wavelengths every 20 nm. For that grid, the weakest fold was 90.2% on seed 71 and 91.8% on seed 137.

![Pass and fail status at all tested wavelength and angle counts, with 31 by 7 highlighted](sampling.png)

## Experiment

- The reference grid has 61 wavelengths from 500 to 1,700 nm in 20 nm steps and nine angles from 0° to 80° in 10° steps. Each reduced grid selects existing samples by rounding equally spaced ideal positions to the nearest reference index. Both endpoints are retained whenever the axis has two or more samples. The single-angle control uses 40°. Both polarizations use the same coordinates. Most intermediate count choices have slightly uneven spacing on the reference grid.
- The direct CNN takes only the selected linear transmission values. There is one input channel per polarization and angle. For each grid, train a separate single CNN with the original 48-channel, seed-71, 250-epoch recipe and the same 0.006 Gaussian training noise. Select the epoch by validation mean absolute error. Evaluation uses clean simulation inputs.
- Each of the five folds has 3,900 training, 100 validation and 1,000 test geometries. Each geometry contributes one held-out prediction per grid. We verified the fingerprints of the paired simulation arrays and checked split IDs, input shapes, training settings, training history, validation checkpoint and test predictions.
- Six clean seed-71 results also appear in the [noise study](../noise_augmentation/README.md#reducing-wavelength-versus-angular-sampling). The sweep reused the [61 × 9 baseline](../sparse_cnn/README.md) and the 31 × 9, 61 × 5, 21 × 9, 61 × 3 and 31 × 5 fits. Count each of those results once when comparing evidence across studies.
- We first tested 64 grids that cover one to nine angles. We then tested 33 additional grids near the observed pass boundary, including every intermediate angle count for the exactly spaced 31-wavelength grid. The confirmation panel was determined using the primary results before evaluating the second initialization. Seed 137 uses the same architecture, training settings, data and folds.

## Interpreting the comparison

The empirical cutoff applies to the **pooled 5,000 geometries**. Individual folds and training seeds can fall on different sides of 90%. The per-grid Wilson intervals describe geometry-level uncertainty with fixed fits. The search used the held-out scores to choose which grids to refine and report. Those intervals omit the effects of grid selection and retraining. The second initialization tests sensitivity to the training seed on the same geometries.

Alongside the first-seed minimum, we included the cheapest grid that had at least 91% pooled success and passed in every fold as a control with more margin. The [confirmation plan](confirmation_plan.json) records the full panel before second-seed scoring.

The smallest passing grid is a minimum **among the tested layouts**. Nearby grids may gain or lose informative wavelengths because the chosen sample sets are not always nested. Other placements, grating families, physical chips, measurement noise, or a different CNN recipe may give a different sampling requirement. Reading counts describe the model inputs. Acquisition time also depends on the instrument.

## Reproduce

To retrain, install the [project dependencies](../requirements.txt) and prepare the checksum-verified, paired TE/TM simulation maps. The data preparation guide includes the pinned public dataset and a command for reusing existing staging arrays. Training uses CUDA-enabled PyTorch. [Dataset preparation](../shared/README.md)

From the repository root, run the following stages in order. The first command trains the full-grid reference for seed 71. The fixed-plan run uses the published grid lists and reuses completed folds. The placement stages train the additional layouts before the strict models are compared with their matched vanilla baselines. Training results may vary slightly across hardware.

```sh
python -B -m experiments.sparse_cnn.train --mode sparse
python -B -m experiments.resolution.run --fixed-plan
python -B -m experiments.resolution.placements.train
python -B -m experiments.resolution.placements.train --manifest followup_manifest.json
python -B -m experiments.resolution.placements.score
python -B -m experiments.resolution.score_tolerances
python -B -m experiments.resolution.strict_training.train
python -B -m experiments.resolution.strict_training.score
python -B -m experiments.resolution.predictions --build
```

- [Initial search protocol](protocol.json) and [final tested coordinate counts](final_protocol.json)
- [Scores, exact wavelengths and angles, per-fold results and errors by dimension](results.json)
- [Second-initialization scores for each fold and grid](confirmation.json)
