# Choosing wavelengths and angles for the vanilla CNN

**31 wavelengths × 6 angles passed with both training seeds.** Take 500–1,700 nm in 40 nm steps and use **0°, 10°, 30°, 40°, 50°, and 70°**. Measuring TE and TM at each wavelength–angle pair gives 372 scalar readings per grating, 14.3% fewer than the previous passing 31 × 7 layout.

Of 31 new layouts, seven used 31 × 6 and 24 used fewer readings. This was the only new layout to recover period, ridge width, and height within 20 nm on at least 90% of the 5,000 held-out simulated a-Si:H gratings with each seed.

| Layout | TE + TM readings | Seed 71 | Seed 137 |
|---|---:|---:|---:|
| Original 31 × 7 | 434 | 4,511 (90.22%) | 4,548 (90.96%) |
| Original 31 × 6 | 372 | 4,495 (89.90%) | 4,530 (90.60%) |
| **31 × 6 with the angles above** | **372** | **4,521 (90.42%)** | **4,562 (91.24%)** |
| 30 × 6, remove 1,700 nm from the passing layout | 360 | 4,487 (89.74%) | 4,509 (90.18%) |
| 31 × 5, remove 40° from the passing layout | 310 | 4,448 (88.96%) | 4,510 (90.20%) |

Removing 1,700 nm came closest among the cheaper layouts. It fell 13 gratings short on seed 71. Removing 40° was the best five-angle result by its weaker seed. Cropping the wavelength range more aggressively also reduced accuracy. With the six angles fixed at 0°, 10°, 30°, 50°, 70°, and 80°, a 31-point 500–1,700 nm grid reached 89.42% and 90.86%. Sampling 620–1,220 nm at the native 20 nm step gave 59.38% and 60.08% with the same number of readings.

![Selected wavelengths, selected angles and the two held-out success rates for all tested layouts. Green highlights the new layout that passes both seeds.](placements.png)

## Reliability

The passing layout cleared the threshold by 21 and 62 gratings for seeds 71 and 137. An independent CPU replay from the original TE/TM maps gave 4,519 and 4,562 passes. Exactly 4,283 gratings (85.66%) passed with **both** seeds on the same geometry. This is a stricter measure than asking each seed to reach 90% separately. [CPU replay](replay_w31_a6_mid.json)

Across the five 1,000-grating folds, pass counts were 917, 897, 898, 911 and 898 for seed 71, and 919, 906, 920, 901 and 916 for seed 137. The per-seed 95% Wilson intervals were 89.57–91.21% and 90.42–91.99%. Both seeds used the same geometry splits, and we compared multiple layouts on these gratings. The minimum and margins describe this search on simulated data. Independent geometries would be needed to confirm that the chosen layout reaches 90% on new data. [All scores, folds, and coordinates](results.json)

## Experiment

- The initial panel contains 22 fixed layouts, each with at most 31 wavelengths and six angles. It varies the spread of the angles, the density of wavelength sampling across the band, and the wavelength endpoints. Two layouts use the native 20 nm step within a narrower band. We recorded the coordinates before fitting any model in the panel. [Initial layouts](manifest.json)
- A follow-up starts from the first layout in that panel to reach 90% with both seeds. It tests dropping each of its six angles in turn, dropping the shortest wavelength, dropping the longest, and dropping the two longest. These nine choices were fixed before fitting the follow-up. [Follow-up layouts](followup_manifest.json)
- We retrained one 48-channel residual CNN per layout, fold and seed. Each fold has 3,900 training, 100 validation and 1,000 test gratings. Inputs use linear transmission and training-fold normalization. Each fit used the original 250 epochs and 0.006 Gaussian training noise. Validation mean absolute error selected the checkpoint.
- A grating passes when the predicted period, ridge width and height are **all within 20 nm** of their simulated dimensions. Each seed must pass at least 4,500 of the 5,000 distinct held-out gratings, pooled across the five folds. Both seeds see the same test gratings. The scores also include their intersection so the number of gratings recovered by both runs can be checked directly.
- We verified the source array fingerprints, geometry IDs, saved checkpoints and normalization for each exact set of coordinates. [Scoring code](score.py)

## Reproduction

After completing the [uniform-grid sweep](../README.md#reproduce), use the prepared simulation data and CUDA-enabled PyTorch. From the repository root, run the training commands for both panels, then score the saved folds and render the figure.

```sh
python -B -m experiments.resolution.placements.train
python -B -m experiments.resolution.placements.train --manifest followup_manifest.json
python -B -m experiments.resolution.placements.score
python -B -m experiments.resolution.placements.plot
```

To replay a layout independently on CPU, use its name from the corresponding manifest, for example `python -B -m experiments.resolution.placements.replay --layout w31_a6_mid`.
