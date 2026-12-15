# Can the saved CNN accept fewer samples without retraining?

We took evenly spaced subsets of each 61 × 9 TE and TM map, retaining both endpoints of each axis. Linear interpolation along each reduced axis restored the original input size before the saved normalization and CNN. The experiment adds no noise. Measurements below include both polarizations. A pass requires period, ridge width and height to be within ±20 nm together.

| Wavelengths × angles | Measurements | Seed 71 pass | Seed 71 MAE | CNN average pass | CNN average MAE |
|---|---:|---:|---:|---:|---:|
| 61 × 9 | 1,098 | 93.30% | 4.64 nm | 95.72% | 3.63 nm |
| 31 × 9 | 558 | 79.26% | 7.68 nm | 85.20% | 6.41 nm |
| 61 × 5 | 610 | 85.78% | 6.61 nm | 90.10% | 5.64 nm |
| 21 × 9 | 378 | 54.86% | 13.26 nm | 61.06% | 11.69 nm |
| 61 × 3 | 366 | 38.32% | 17.26 nm | 39.82% | 16.49 nm |
| 31 × 5 | 310 | 69.90% | 9.71 nm | 76.08% | 8.38 nm |

With the fixed model, reducing nine angles to five was less costly than reducing 61 wavelengths to 31. Retaining just three angles led to a large loss. These differences include the effect of feeding interpolated maps to a model trained on real grid points. The separate retraining experiment tests how much accuracy the CNN can recover by adapting to the reduced grid.

Each of the 5,000 gratings appears once as a test case, using its original held-out fold. The model average uses seeds 71, 72 and 73. All 15 checkpoint split lists matched. We reran the full control on the CPU for consistency with the reduced grids. The maximum absolute difference from archived CUDA predictions was 0.327 nm rounded up, with the single-network pass count differing by one (93.30% here and 93.32% archived). CUDA training and evaluation allowed TF32.

After [training the baseline models](../protocol.md#reproduction), run `python -B -m experiments.noise_augmentation.interpolation.run` from the project root. [Scores by fold](summary.csv) and [CPU reload checks](checks.csv) include the full control.
