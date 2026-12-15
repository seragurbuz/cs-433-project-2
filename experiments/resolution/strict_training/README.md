# Training the grating CNN for 5 nm and 10 nm accuracy

A grating passes when its predicted period, ridge width and height are each within the specified tolerance of the simulated dimensions. The target is 4,500 passes among 5,000 held-out gratings for each training seed.

## Selected and full grids

Each pair of percentages gives the results for seeds 71 and 137 in that order. The target-trained column evaluates the CNN trained for that row's tolerance.

| Sampling layout | Tolerance | Original CNN | Target-trained CNN | Change in percentage points |
|---|---:|---:|---:|---:|
| Selected 31 × 6 | 5 nm | 27.24% / 29.24% | 32.42% / 33.92% | +5.18 / +4.68 |
| Full 61 × 9 | 5 nm | 37.22% / 37.96% | 43.46% / 42.64% | +6.24 / +4.68 |
| Selected 31 × 6 | 10 nm | 64.58% / 64.88% | 68.12% / 69.30% | +3.54 / +4.42 |
| Full 61 × 9 | 10 nm | 73.36% / 73.52% | 77.64% / 77.26% | +4.28 / +3.74 |

The selected 31 × 6 grid retains 500–1,700 nm in 40 nm steps, at 0°, 10°, 30°, 40°, 50° and 70°. It uses 372 TE and TM readings. The 61 × 9 grid takes every native sample in the same band, for 1,098 readings. Independently replaying these two grids' 40 target-specific checkpoints on CPU reproduced the reported rates within 0.12 percentage points. [CPU replay](replay.json)

## Sampling results

Target-specific training improved joint accuracy in all 28 matched comparisons across seven acquisition layouts, two tolerances and two seeds. Improvements ranged from 0.14 to 6.40 percentage points. The full grid had the highest accuracy at both tolerances for both seeds. All seven layouts fell below the 90% goal at 5 nm and 10 nm.

| Wavelengths × angles | TE + TM readings | Trained for 5 nm, seeds 71 / 137 | Trained for 10 nm, seeds 71 / 137 |
|---|---:|---:|---:|
| 30 × 6, omit 1,700 nm | 360 | 30.62% / 30.22% | 67.32% / 63.22% |
| 31 × 6, selected angles | 372 | 32.42% / 33.92% | 68.12% / 69.30% |
| 31 × 6, alternative angles | 372 | 31.66% / 32.04% | 66.32% / 68.48% |
| 31 × 7 | 434 | 29.68% / 32.16% | 66.04% / 67.74% |
| 61 × 4 | 488 | 36.44% / 39.64% | 70.76% / 74.06% |
| 31 × 9 | 558 | 34.12% / 34.70% | 69.94% / 69.36% |
| 61 × 9 | 1,098 | 43.46% / 42.64% | 77.64% / 77.26% |

The 61 × 4 grid retained every wavelength and used angles of 0°, 30°, 50°, and 80°. It outperformed 31 × 9 at both tolerances while using 70 fewer scalar readings. On the full grid, the model trained for 10 nm needed tolerances of 15.31 and 15.11 nm to reach 90% on these folds, compared with 16.81 and 16.37 nm for the original CNN. The improvement also carried across scoring thresholds. For example, on the selected 31 × 6 grid, the 5 nm model scored 68.12% / 69.36% at 10 nm, very close to the 10 nm model's 68.12% / 69.30%. [All paired counts, errors and fold scores](results.json)

![Change in joint accuracy for each grid and seed after target-specific training](training_comparison.png)

The original CNN's wider sampling sweep shows how the three tolerances behave as the wavelength or angle count varies independently. The seed-71 figure focuses the wavelength panel on 13–31 wavelengths. [Seed 71](original_resolution_at_tolerances_seed71.png) · [Both seeds, including the full grid](original_resolution_at_tolerances.png)

## What changed

We trained one CNN for a 5 nm tolerance and another for a 10 nm tolerance, starting each fit from scratch. For each training grating, let *E* be the largest absolute error among the three predicted dimensions in nm. At tolerance *t*, the training loss adds the mean of **0.015 × E² / (E² + t²)** to the original regression loss. The added penalty equals half its maximum at the target tolerance. We checked the validation set every 10 epochs and picked the checkpoint that recovered the most gratings at the chosen tolerance, breaking ties by lowest mean absolute error.

The comparison uses the same 48-channel CNN, raw paired TE/TM inputs, training-fold normalization, noise augmentation, optimizer settings and 250 epochs as the vanilla benchmark. Each of five folds has 3,900 training, 100 validation and 1,000 held-out test gratings. Seeds 71 and 137 share the same folds. Each reported percentage pools one held-out prediction per geometry from a single seed.

The seven sampling layouts cover 360–1,098 scalar transmission readings per grating. They include the earlier 20 nm winner, an alternative placement at the same cost, a 30 × 6 reduction, and the full 61 × 9 grid. We chose these layouts using the earlier sampling study and recorded both protocol files before training the new models. The comparison estimates the combined effect of the new loss and checkpoint rule on the existing simulation benchmark. [Main protocol](protocol.json) · [Additional placements](protocol_addendum.json)

## Reproduce

From the project root, first run the [baseline and placement steps](../README.md#reproduce) through `experiments.resolution.score_tolerances` with CUDA-enabled PyTorch.

```sh
python -B -m experiments.resolution.strict_training.train
python -B -m experiments.resolution.strict_training.score
python -B -m experiments.resolution.strict_training.plot_training
python -B -m experiments.resolution.strict_training.plot_original_resolution
python -B -m experiments.resolution.strict_training.plot_original_resolution --seed-71-only
```
