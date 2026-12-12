# Rectangular grating geometry recovery

This project estimates the **period, ridge width, and height** of simulated a-Si:H gratings from paired TE and TM zeroth-order transmission maps. It includes two trained approaches.

| Method | How it recovers geometry | Default grid per polarization |
|---|---|---|
| [Direct CNN ensemble](direct_image/README.md) | Three CNNs predict the dimensions directly from the scans and their outputs are averaged. | 61 wavelengths × 9 angles, 500–1,700 nm and 0–80° |
| [Dense MLP with inverse search](dense_mlp/README.md) | A forward MLP predicts transmission for candidate geometries. The inverse solver starts from training references and a candidate library, then refines the geometry to fit the scans. | 301 wavelengths × 51 angles, 1,000–1,600 nm and 0–50° |

## Try the shipped checkpoints

From the repository root, use Python 3.14 and install the project dependencies. Both examples support CPU and CUDA and run with the shipped files.

```sh
python -m pip install -r requirements.txt
python -m direct_image.predict direct_image/example.npz
python -m dense_mlp.predict --point 710 257 145 1300 20
```

- The **CNN example** recovers approximately `[467.85, 272.47, 954.08]` nm from a fold-1 test scan pair whose dimensions are `[468, 275, 953]` nm. See the [input format and fold selection](direct_image/README.md#use-the-trained-models).
- The **MLP example** is a forward prediction at 1,300 nm and 20°, with expected transmission fractions of **0.4603 TE** and **0.9779 TM**. Geometry recovery from scans uses the same checkpoint and a prepared training reference library. See the [inverse prediction command](dense_mlp/README.md#infer-dimensions-evaluate-or-retrain).

## Comparison on 500 shared test gratings

The robustness evaluations use the same 500 held-out simulated geometries. MAE averages the absolute errors across period, width, and height. Joint success requires all three errors to be within 10 nm.

| Measurement condition | CNN MAE (nm) | MLP + search MAE (nm) | CNN joint success | MLP + search joint success |
|---|---:|---:|---:|---:|
| Clean | 3.785 | 1.409 | 79.60% | 95.60% |
| Independent pixel noise, σ = 0.01 | 3.981 | 1.409 | 78.36% | 96.12% |
| Shared gain variation, σ = 2% | 5.992 | 2.968 | 65.08% | 86.72% |

The noisy rows average five draws. Each system uses its own optical grid and inference procedure. The CNN results here are from its CUDA run and the MLP results are from its CPU run. In the CNN sampling sweep, doubling wavelength spacing from 20 to 40 nm reduced joint success to 57.0% with interpolation back to the CNN input grid. For the full protocols and results, see the [CNN robustness experiments](direct_image/robustness/README.md) and [MLP robustness experiments](dense_mlp/README.md#test-robustness-to-measurement-noise).

## CNN development results

Across five folds, the three-CNN ensemble recovered all three dimensions within ±20 nm on **4,786 of 5,000** clean simulated gratings (**95.72%**). The original CNN reached 42.58%, and the strongest single higher-capacity CNN reached 95.02%. An exploratory local correction using labeled training scans reached 97.14%. The correction was chosen after inspecting errors and needs independent validation. The [CNN results](direct_image/README.md#results) give the full table and per-fold details.

## Reproduce and inspect

Both pipelines use the same pinned release of 5,000 paired simulated gratings. Download the raw release once, then follow the preparation instructions for each grid. The `Dataset/` folder contains a smaller simulation sample and the [real chip4 TE/TM measurements](Dataset/chip4/measurements.zip).

- [CNN training and evaluation](direct_image/README.md) covers the 15 checkpoints across five folds and three training configurations, and links to [CNN data preparation](expanded_study/README.md).
- [Dense MLP training and evaluation](dense_mlp/README.md) covers [MLP data preparation](dense_mlp/README.md#prepare-the-paired-scans), the archived split, and the epoch-100 checkpoint.
- [CNN ablation study](direct_image/ablation/README.md), [local regression](direct_image/local/README.md), and [earlier baseline predictions](matched_best_study/README.md) document the CNN development experiments.
