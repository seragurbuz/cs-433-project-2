# Direct recovery of grating dimensions from paired transmission images

**Three CNNs averaged together recovered 4,786 of 5,000 simulated gratings within ±20 nm on all three dimensions (95.72%).** They need only TE and TM images and the saved weights at inference. The earlier direct CNN passed on 2,129 (42.58%) using the same pixels and geometry splits. The strongest single new network reached 95.02%.

The highest observed pass rate was **97.14%** when the CNN predictions were adjusted using similar labeled training images. This extra method needs a reference bank. None of the new predictors calls an electromagnetic simulator, uses a learned forward model or optimizes a candidate geometry.

## Results

Each tolerance requires period, ridge width and height to pass together. MAE averages all 15,000 absolute dimension errors. Every row covers the same 5,000 unique held-out geometries.

| Method | ±5 nm | ±10 nm | ±20 nm | MAE (nm) |
|---|---:|---:|---:|---:|
| Earlier direct CNN | 2.00% | 12.22% | 42.58% | 14.66 |
| New CNN, seed 71 | 37.22% | 73.36% | 93.32% | 4.64 |
| New CNN, seed 72 | 47.08% | 79.16% | 95.02% | 3.99 |
| New CNN, seed 73 | 38.18% | 72.12% | 92.98% | 4.73 |
| **Three-CNN average** | **52.42%** | **82.86%** | **95.72%** | **3.63** |
| Local image regression | 61.20% | 84.76% | 94.88% | 3.38 |
| Equal average of CNN and local estimates | 67.44% | 88.88% | 96.68% | 2.89 |
| CNN with limited local correction, exploratory | 67.82% | 89.32% | 97.14% | 2.79 |
| Earlier forward model + search, different optical grid | 83.34% | 93.86% | 98.30% | 1.78 |

The three-CNN average reduced period, width and height MAE to 3.61, 2.04 and 5.24 nm, respectively. At ±20 nm it recovered 2,709 cases the earlier CNN missed and lost 52 earlier successes. Its net gain was 53.14 percentage points, with a paired 95% bootstrap interval of 51.72–54.60 points. The five individual fold pass rates were 95.8%, 96.1%, 95.9%, 96.1% and 94.7%.

The local predictor estimates geometry by combining the known dimensions of training images that resemble the query. Its occasional large errors raised the worst error of the plain combined estimate to 213.3 nm. After inspecting these results, we tried limiting the correction to half the ±20 nm tolerance. For each dimension the rule is `cnn + 0.5 × clip(local − cnn, −20, 20)`, followed by a feasible-width check. It recovered 4,857 gratings and had 88.3 nm worst error. The fold rates were 97.5%, 97.4%, 96.4%, 97.6% and 96.8%. This last rule needs independent confirmation.

[Full scores by fold](summary.csv) · [Paired comparisons](paired.csv) · [Every prediction](predictions.csv) · [Checkpoint checks](checks.csv) · [Local regression details](local/README.md)

## What changed

* **Inputs.** Each image contains zeroth-order transmission fractions at 61 wavelengths (500–1,700 nm every 20 nm) and nine incidence angles (0–80° every 10°). The network treats the two polarizations at all nine angles as 18 traces across wavelength. It uses no geometry IDs, filenames or label information as inputs. Each pixel's mean and standard deviation come from the training fold.
* **Network.** A five-point convolution feeds four residual blocks with two three-point convolutions each, SiLU activations and residual scaling. A factor-two pooling layer follows block two. One final convolution and pooling over six wavelength bands feed a dense head with 128 and 64 hidden units. The implementation uses height-one 2D kernels for these 1D operations. The network estimates scaled period, width divided by period and height. A deterministic conversion returns feasible dimensions in nm.
* **Training.** AdamW with weight decay 0.01, shuffled batches of 156, smooth L1 loss with beta 0.08, gradient norm limit 1, eight-epoch learning-rate warmup and cosine decay. The training script uses three optimizer warm-up batches before CUDA graph capture. Gaussian noise is added to training inputs each time they are used. Each fold retains the lowest validation MAE among checks every ten epochs. We changed multiple settings together, so this comparison cannot attribute the improvement to one change.

| Seed | Channels | Parameters | Epochs | Peak LR setting | Noise SD in transmission units |
|---|---:|---:|---:|---:|---:|
| 71 | 48 | 112,451 | 250 | 0.0018 | 0.006 |
| 72 | 64 | 174,723 | 400 | 0.0018 | 0.004 |
| 73 | 48 | 112,451 | 350 | 0.0014 | 0.008 |

## Evaluation limits

The [existing five folds](../shared/cv_split.py) have 3,900 training, 100 validation and 1,000 test geometries each. For each test image, only the three models trained on its corresponding fold contribute. The local method also excludes test and validation images from its bank. The evaluator verifies all split IDs, unique geometries, image arrays, validation selections and saved CNN predictions. Prediction differences after reloading all 15 networks were below 0.001 nm.

The project has used this simulation release repeatedly. Treat these results as exploratory out-of-fold estimates. The paired bootstrap resamples 5,000 whole gratings 5,000 times with fitted models fixed. It omits retraining and model-selection uncertainty. The earlier forward reference used 30,702 readings over a different optical range, versus 1,098 here. It is context for the size of the remaining precision gap. The earlier 99.2% result on a separate 500-case split is outside this comparison. None of these scores measures performance on laboratory scans.

## Explore the results

[Architecture ablations](ablation/README.md) separate the effects of network size and training. [Robustness tests](robustness/README.md) measure sensitivity to simulated noise, gain, calibration, sampling density and spectrometer bandwidth. Use `python -m experiments.verify` from the repository root to check the saved fold scores without retraining.

## Use the trained models

First follow [the training steps below](#reproduce-the-study). This folder includes the original predictions and a simulated example. The three training commands generate the 15 fold checkpoints locally.

From the project root, use the existing Python environment with NumPy, PyTorch, SciPy, pandas and threadpoolctl. CNN inference supports CPU or CUDA and needs only the saved fold checkpoints. The local correction also needs the prepared arrays. The sample file contains only TE and TM for fold 1 test grating 2010. Its actual dimensions are 468, 275 and 953 nm.

```powershell
python -B -m experiments.sparse_cnn.predict experiments/sparse_cnn/example.npz
python -B -m experiments.sparse_cnn.predict experiments/sparse_cnn/example.npz --limited
```

For a new grating, provide an NPZ with keys `TE` and `TM`, each a 61 × 9 wavelength-first image or a full 601 × 81 native grid covering the same range. Do not supply rendered color maps. The full grid is subsampled every tenth point on each axis. The default uses fold 1. For an existing dataset grating, use its held-out fold in [predictions.csv](predictions.csv) to avoid training overlap.

## Reproduce the study

Use the [expanded dataset preparation](../shared/README.md), including its staging arrays, and the [archived baseline predictions](baseline/results/). CUDA is required to retrain. Existing `best.pt` files are loaded automatically. For clean retraining use a separate copy without generated seed folders.

```powershell
python -B -m experiments.sparse_cnn.train --mode sparse
python -B -m experiments.sparse_cnn.train --mode sparse --seed 72 --width 64 --epochs 400 --noise 0.004
python -B -m experiments.sparse_cnn.train --mode sparse --seed 73 --epochs 350 --noise 0.008 --lr 0.0014
python -B -m experiments.sparse_cnn.local.predict
python -B -m experiments.sparse_cnn.local.inference --verify
python -B -m experiments.sparse_cnn.evaluate
```

The [shared CNN](../shared/residual_cnn.py), [trainer](train.py), [inference code](predict.py) and [evaluator](evaluate.py) use paths relative to this project. Training writes per-fold models, histories and predictions to the three `sparse_*` directories.
