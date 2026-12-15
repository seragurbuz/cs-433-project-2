# Isolating activation and learning rate on the original direct CNN

The [exact replay](reproduce.py) imports `experiments.sparse_cnn.baseline.cnn.run_fold` and directs its output to this folder. Five fresh CPU fits produced **identical saved values for all 15,000 predicted dimensions**, with 2,129 of 5,000 geometries within ±20 nm on all three dimensions. The fold counts were 458, 415, 454, 372 and 430. [Replay details](summary.csv)

The [two-factor experiment](factorial.py) keeps the original model and training procedure, including the same seed (42), initial weights, shuffle, noise sequence, two 20-channel residual blocks, 64-image batches, Smooth L1 beta 0.5, AdamW weight decay 0.002 and final readout at epoch 100. Every outer fold has 3,900 training images, 100 unused validation images and 1,000 clean test images. Each image is a pair of 61 × 9 TE and TM maps of zeroth-order transmission. One percent Gaussian noise is added to half of training images per epoch, with clipping to [0, 1].

* **SiLU** replaces all six ReLUs, including the two activations after the residual additions. Parameter initialization is unchanged.
* **Scheduled learning rate** multiplies 0.001 by `min(epoch / 8, 1) × [0.015 + 0.985 × (1 + cos(π × epoch / 100)) / 2]`. The original comparison uses a constant 0.001. The schedule has a smaller cumulative learning rate. This experiment tests that complete schedule with the short budget. It cannot distinguish warmup, decay and total learning rate separately.

[Scores by fold and pooled](factorial.csv) · [Paired contrasts](contrasts.csv)

| Activation | Learning rate | All three within ±20 nm | MAE (nm) |
|---|---|---:|---:|
| ReLU | Constant | 2,129 / 5,000 (42.58%) | 14.66 |
| SiLU | Constant | 3,013 / 5,000 (60.26%) | 11.32 |
| ReLU | Scheduled | 1,751 / 5,000 (35.02%) | 16.44 |
| SiLU | Scheduled | 2,421 / 5,000 (48.42%) | 13.71 |

At a constant learning rate, substituting SiLU improved the ±20 nm pass rate in every fold, by 14.9 to 22.4 percentage points. The pooled gain was 17.68 points (paired 95% interval 15.88 to 19.44). SiLU also helped under the schedule, by 13.40 points (11.58 to 15.22). With the old 100-epoch budget, the schedule reduced the pass rate by 7.56 points with ReLU and 11.84 with SiLU. The two changes together improved on the original by 5.84 points (4.00 to 7.66). These effects apply to the original model and optimizer settings. They cannot be added to effects measured on a larger or longer-trained model.

The [contrast analysis](contrasts.py) compares the same test geometries within each fold. Positive gains and MAE reductions favor the change. The interaction is the effect of adding SiLU under the new schedule minus its effect under a constant rate. Percentile intervals bootstrap 5,000 times, sampling 1,000 geometries with replacement inside each held-out fold and retaining the paired predictions. They condition on the five trained fits, excluding variation across new training sets or random seeds.

## Reproduce

Run these commands from the project root with the prepared 5,000-grating array archive and original archived predictions in place. Existing predictions in this subfolder are reused. To force retraining use a fresh copy with only the scripts in this subfolder. No parent-folder experiment outputs are rewritten.

```powershell
python -B -m experiments.sparse_cnn.ablation.original_check.reproduce
python -B -m experiments.sparse_cnn.ablation.original_check.factorial
python -B -m experiments.sparse_cnn.ablation.original_check.contrasts
```
