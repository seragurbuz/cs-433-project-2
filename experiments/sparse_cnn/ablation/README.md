# What improved direct grating prediction?

The biggest gains came from **wider convolutional layers** and **larger fully connected output layers**. Switching from ReLU to SiLU helped too. Once those changes were in place, the extra residual blocks added little at 100 epochs. Longer training especially improved precision at the tightest tolerance.

Every percentage counts a grating as a success only when period, ridge width **and** height are each within ±20 nm, unless another tolerance is specified. Each configuration has one held-out estimate per grating across the same five folds. A percentage point (pp) is 50 of the 5,000 gratings.

## Reproducing the original gap

The original [CPU training code](../baseline/gaussian_resnet.py) reproduced **2,129/5,000 (42.58%)**, matching all 15,000 archived dimension values. The strongest archived single CNN passed **4,751/5,000 (95.02%)**. The three-network average passed 4,786, adding 0.70 pp. Those archived models differ in several ways, including initialization, so the controlled experiments below use a common training harness.

| GPU rerun, lowest validation MAE | Original training, 100 epochs | Revised training, 100 epochs | Revised training, 400 epochs |
|---|---:|---:|---:|
| Original architecture | 41.32% | 38.76% | 57.48% |
| Revised architecture | 87.14% | 89.62% | 95.04% |

Using the original training settings, the network redesign added 45.82 pp. With revised 400-epoch training it added 37.56 pp. Averaging these two orders of making the changes assigns **41.69 pp to the architecture** and **12.03 pp to the training recipe** in the controlled 53.72 pp gap. These numbers describe this experiment. The historical gain was 52.44 pp. With final weights in every cell, the corresponding four scores were 40.92%, 86.18%, 57.80% and 95.18%, confirming the same broad result.

The 400-epoch rerun's predictions differ from the archived single CNN's by up to 10.97 nm on an individual dimension, although the overall success tally differs by only one grating. The ablation harness runs a fresh training trajectory. Its results are distinct from reloading the archived weights.

## Which parts of the architecture mattered?

![Success rates for 16 CNN variants and contributions of four changes](architecture.png)

All 16 combinations use the revised 100-epoch training settings. The original network layout starts at 38.76% under those settings. Turning on all four changes brings it to 89.62%. To handle interactions, we measured the incremental contribution of each change in all 24 possible orders and averaged those increments. This is an exact Shapley decomposition of this particular 50.86 pp difference.

| Change | Added first | Added last | Average contribution | Range of fold averages |
|---|---:|---:|---:|---:|
| 20 → 64 convolutional channels | +34.46 | +12.62 | **+23.78 pp** | +23.30 to +24.58 |
| Replace the 32-unit output head with 128 then 64 hidden units | +27.48 | +7.86 | **+17.62 pp** | +17.00 to +18.59 |
| ReLU → SiLU | +14.22 | +6.96 | **+9.76 pp** | +9.35 to +10.13 |
| Revised residual and pooling layout | +1.34 | −0.78 | **−0.30 pp** | −1.15 to +0.89 |

For example, 20 → 64 channels alone took the old layout from 38.76% to 73.22%. Increasing the output layers alone gave 66.24%. Doing both gave 83.54%, then switching to SiLU gave 90.40%. These overlapping gains explain why adding up isolated improvements overstates their combined benefit. The architecture table and the broader architecture/training comparison use different baselines and must not be added together.

The layout change bundles two → four residual blocks, intermediate downsampling, one extra convolution, residual scaling, removal of the activation after the skip addition, and eight → six final pooling bins. In a separate depth-only test, keeping the revised layout and removing one block from each side of the middle pooling layer yielded 88.68% versus 89.62% for four blocks. This distinguishes a small depth effect from the combined layout change.

For a longer check, we retained the original two-block layout and gave it 64 channels, the larger output head, SiLU and the full 400-epoch training recipe. It recovered **94.42%** with 4.38 nm mean absolute error, versus **95.04%** with 3.95 nm for the revised layout. The two layouts have 129,347 and 174,723 parameters, respectively.

### Independent check using the exact original code

| Old CNN after 100 epochs | Fixed learning rate 0.001 | Warmup and cosine with peak setting 0.001 |
|---|---:|---:|
| ReLU | 42.58% | 35.02% |
| SiLU | 60.26% | 48.42% |

The [original CPU experiment](original_check/README.md) kept the starting weights, shuffle order, noise, architecture size and epoch budget fixed. Changing just the activation improved the pass rate by 17.68 pp at the original constant learning rate and 13.40 pp with the schedule. Changing just the schedule reduced the pass rate here. Its smaller cumulative learning rate matters over a short training budget.

## Training and evaluation

The 100-epoch and 400-epoch runs each use a complete warmup and cosine schedule fitted to their own length. On the revised architecture, increasing duration raised ±20 nm recovery from 89.62% to 95.04%, a gain in every fold (4.4 to 7.6 pp). At ±5 nm it rose from 25.84% to 47.98%. The mean absolute error across dimensions fell from 5.72 to 3.95 nm. Using the final checkpoint instead of the one with lowest validation MAE yielded 95.18% at 400 epochs. Checkpoint selection did not explain the gain.

The following tests changed one setting at a time in the revised 100-epoch network. Positive changes improve the ±20 nm pass rate relative to its 89.62% baseline. The effect of a change depends on the rest of the recipe.

| Variant | Within ±20 nm | Change (pp) | MAE (nm) |
|---|---:|---:|---:|
| Revised 100-epoch reference | 89.62% | 0.00 | 5.72 |
| 64 images per batch instead of 156 | 94.00% | +4.38 | 4.61 |
| Original loss transition, Smooth L1 beta 0.5 instead of 0.08 | 83.92% | −5.70 | 7.09 |
| Original noise, 1% on half of training scans with clipping | 89.24% | −0.38 | 5.79 |
| No Gaussian noise | 89.64% | +0.02 | 5.75 |
| Original input and target scaling | 89.44% | −0.18 | 5.76 |
| No gradient clipping | 89.80% | +0.18 | 5.75 |
| Original weight decay, 0.002 | 89.98% | +0.36 | 5.70 |
| Unscaled residual branch, multiplier 1 instead of 0.35 | 91.92% | +2.30 | 5.31 |
| Constant 0.0018 instead of warmup and decay | 90.54% | +0.92 | 5.87 |
| Warmup and decay with peak setting 0.001 | 82.00% | −7.62 | 7.41 |

At a constant 0.001 the revised network scored 85.94%. A constant rate of 0.0018 raised that to 90.54%. At the higher setting, warmup and cosine decay improved MAE slightly but produced essentially the same final-epoch pass rate (89.70% vs 89.66% constant). Validation selection accounts for some variation in the table. The CPU result and these schedule controls caution against attributing the overall jump to cosine decay.

Batch size and optimizer updates are linked. Over 100 epochs the size-64 run made 6,103 updates, versus 2,503 at size 156. The size-156 run made 10,003 updates over 400 epochs. The smaller batch got within 1.04 pp of the long run on ±20 nm recovery, although it lagged by 9.76 pp at ±5 nm. This experiment cannot separately identify the effects of batch size and update count.

## Protocol and limitations

* Inputs are the same simulated TE and TM zeroth-order transmission maps, each 61 wavelengths × 9 angles. The original arrays and the new staging arrays agree exactly after channel reordering. Grating IDs define splits only. Each fold has 3,900 training, 100 validation and 1,000 held-out gratings. Input normalization uses training data exclusively. The target coordinates are period, width/period and height.
* The original CPU baseline uses seed 42, size-64 batches, AdamW at 0.001 with decay 0.002, Smooth L1 beta 0.5, training-set normalization and 1% Gaussian noise on half the images, clipped to [0,1]. It uses final weights. The [CPU replay](original_check/summary.csv) preserves the original implementation.
* The GPU harness fixes seed 72, interleaves polarization channels, uses equivalent height-one convolution kernels, and makes three optimizer warmup updates before each run. Its old settings approximate the original recipe on GPU. Different random streams, kernel implementations, initialization and checkpoint rules make the GPU control distinct from the exact CPU replay. The 100-epoch revised settings use 156 images per batch, an eight-epoch warmup and cosine decay with a 0.0018 peak setting, weight decay 0.01, gradient clipping at norm 1, Smooth L1 beta 0.08, 0.4% unclipped noise on all images and fixed target scaling. Unless otherwise indicated, selection minimizes validation MAE among checkpoints every ten epochs. Scores at the final epoch are retained separately.
* The architecture sweep uses one training seed across five folds. The folds share training data. Effects reflect the chosen configurations and include interactions. Small differences can change with initialization. These simulations have been examined in earlier experiments, so results are exploratory. Fresh measurements are needed to establish performance on physical gratings. Noise controls measure recovery on clean test inputs only.
* [Scores](scores.csv) and [folds](folds.csv) contain the validation-selected and final variants. [Paired effects](effects.csv) count changes in pass status on individual gratings. The conditional standard error describes grating-level variation with the fitted models fixed. [Architecture combinations](factorial.csv), [contributions](architecture_effects.csv) and [training audit](audit.csv) support the comparisons. Retraining creates local NPZ files in `runs/seed72` with IDs, true dimensions, predictions, validation histories and settings. GPU runs retain predictions instead of a new set of deployable checkpoints. The [baseline CNN](../README.md) has its own training commands.

## Verify the saved results on CPU

Run these commands from the repository root with the [experiment dependencies](../../requirements.txt).
The scorer checks the six published tables and the factor codes against the
[saved predictions](fold_predictions.npz). Neither command requires training or a dataset download.

```sh
python -m experiments.sparse_cnn.ablation.score
python -m experiments.sparse_cnn.ablation.factors
```

The archive contains all 165 simulated fold results from `cnn-increased-capacity` at
`d32847a`. Each of the 33 configurations includes the training settings, validation
history, selected and final predictions, and training diagnostics. They share the
same split indices and true dimensions. The first axis indexes folds 1 through 5.
This example reads the first fold of the revised 400-epoch model.

```python
import numpy as np

with np.load("experiments/sparse_cnn/ablation/fold_predictions.npz", allow_pickle=False) as data:
    ids = data["test"][0]
    truth_nm = data["truth"][0]
    predicted_nm = data["full__selected"][0]
```

## Repeat training

Prepare the [sparse maps](../../shared/README.md). The [original baseline replay](original_check/README.md)
uses CPU. The following commands repeat the controlled sweep on CUDA and save new tables,
a compressed prediction archive and a plot under `runs/seed72/results/` inside this folder.

```sh
python -m experiments.sparse_cnn.ablation.run --runs study
python -m experiments.sparse_cnn.ablation.score --local 72
python -m experiments.sparse_cnn.ablation.plot --local 72
```

Training reuses completed folds. The local scorer requires all five folds for every
configuration before writing any results. Use `--seeds` to choose a different training
seed and pass the same number to both `--local` options.
