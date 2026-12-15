# Predicting dimensions from nearby transmission images

Using only the two image channels, the local ensemble recovered all three dimensions within ±20 nm for **4,744 of 5,000 simulated gratings (94.88%)**. Mean absolute error was **3.38 nm**. Every prediction is out of fold. The five test-fold pass rates were 95.9%, 93.4%, 93.6%, 97.3% and 94.2%.

## How it works

1. Smooth each image along wavelength and angle to reduce the influence of narrow resonances. Standardize each pixel with the training mean and standard deviation. Neither smoothing nor normalization mixes images across samples.
2. Find training images closest to the query in standardized pixel space. A single nearest neighbor can be a poor match. Instead, find coefficients that approximate the query by combining its neighbors' images.
3. Apply those same coefficients to the neighbors' known periods, widths and heights. Estimates can interpolate or extrapolate locally. Bound outputs using the geometry ranges. For the ensemble, take the median of seven validation-selected predictions separately for each dimension.

This is nonparametric supervised regression. It retains a labeled image library and solves a small linear system for each query. It requires no physics simulation, forward neural network or iterative search over grating dimensions. It is not a standalone neural network.

For image differences D with one row per neighbor and squared distances d, the regularized matrix is A = D Dᵀ + λ diag(d × (d / min(d))^(p−1)). Solve A u = 1 and normalize the result by its sum. These weights can be negative. The regularization penalizes reliance on distant neighbors.

## Results

| Estimator | Within ±5 nm | Within ±10 nm | Within ±20 nm | MAE |
|---|---:|---:|---:|---:|
| Single nearest neighbor | 1.60% | 10.34% | 36.64% | 16.42 nm |
| 12 neighbors, raw images | 37.08% | 62.44% | 81.80% | 6.35 nm |
| 12 neighbors, smoothed images | 54.30% | 79.08% | 91.80% | 4.16 nm |
| Validation-selected local ensemble | 61.20% | 84.76% | **94.88%** | **3.38 nm** |

The fixed 12-neighbor estimators use λ = 0.005 and p = 2. The smoothed version uses Gaussian standard deviations of 1.8 wavelengths and 0.45 angle steps in grid units. For the ensemble, seven smoothing settings and fourteen neighbor and regularization settings produce 98 candidates. Each fold uses its own 100 validation examples to rank candidates separately by mean absolute error per dimension. Final errors averaged 4.16 nm for period, 1.67 nm for width and 4.32 nm for height.

Each outer fold trains on 3,900 gratings, validates on 100 and tests on 1,000. The [earlier direct CNN](../baseline/README.md) used the same splits and the same two 61 × 9 inputs. The local method uses clean simulated zeroth-order transmission only. The images cover wavelengths 500–1,700 nm in 20 nm steps and angles 0–80° in 10° steps. Exploratory comparisons used fold 1 validation, and this dataset has been studied before. These results need confirmation on new geometries or instrument data. A library-based predictor can struggle if the training images poorly represent the new scan.

[All fold metrics](summary.csv) · [Per-image predictions](predictions.csv) · [Validation scores](validation.csv) · [Initial kernel comparison](pilot.csv) · [Local smoothing pilot](local_pilot.csv)

## Reproduce and use

Run from the project root with the prepared [expanded dataset](../../shared/README.md) available. The first two commands reproduce the optional validation pilots. The third writes the predictions, scores and fold-specific settings. The final command checks a single-image prediction against the saved batch for 10 examples per fold.

```powershell
python -B -m experiments.sparse_cnn.local.kernel
python -B -m experiments.sparse_cnn.local.predict --pilot
python -B -m experiments.sparse_cnn.local.predict
python -B -m experiments.sparse_cnn.local.inference --verify
```

To predict from a new scan, pass a NumPy array in TE, TM order with shape (2, 61, 9) or (N, 2, 61, 9). Each entry is a transmitted fraction in [0, 1]. Loading reconstructs a fold's reference bank once. The output is an N × 3 array of periods, widths and heights in nanometers.

```python
from experiments.sparse_cnn.local.inference import load_model
model = load_model(fold=1)
dimensions_nm = model.predict(pair)
```

The [single-scan check](single_check.json) reproduced all 50 probed estimates to 0.0000001 nm. Per-fold median CPU times for these probes ranged from 7.4 to 13.9 ms, excluding loading and bank construction. This is a small functional check under shared load.
