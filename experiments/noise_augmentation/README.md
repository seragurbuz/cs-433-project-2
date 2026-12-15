# How sensitive is the default CNN to noise and scan resolution?

**Mixed augmentation gave the highest joint accuracy across the simulated noise conditions in the table.** A separate sampling comparison found that five angles retained nearly all of the clean accuracy at 61 wavelengths. We have not trained a combined five-angle, mixed-artifact model.

We ran 45 new fits across the original five geometry folds. The baseline is the training script's default single CNN, seed 71 with 48 channels and 250 epochs. All pass rates require period, ridge width **and** height within ±20 nm on the same grating. The 5,000 simulated a-Si:H geometries each appear in one test fold. Each random test uses three draws per grating. One percentage point (pp) of transmission equals 0.01 in the input.

![Comparison of input grids and training methods](results/comparison.png)

## Noise and extra reflection loss

The mixed model saw randomized Fresnel reflection losses, Gaussian noise and occasional gain or offset drift on individual traces during training. We kept the original three geometry outputs. These are synthetic stress tests. The two-interface condition represents a deliberately challenging extra uncoated window with index 1.50. The training range of indices includes this value. The results establish robustness to the modeled effects, with no experimental validation on physical scans.

| Held-out input | Default training | Gaussian 2 pp | Fresnel augmentation | Mixed augmentation |
|---|---:|---:|---:|---:|
| Clean | 93.32% | 94.24% | 93.54% | **94.70%** |
| Gaussian 2 pp | 90.72% | 93.50% | 91.03% | 94.15% |
| Gaussian 5 pp | 71.97% | 87.69% | 74.45% | 89.35% |
| Uniform 2 pp | 90.39% | 93.44% | 91.04% | 94.13% |
| Photon counting | 91.81% | 93.18% | 91.93% | 94.09% |
| Gain drift 5% | 78.27% | 82.33% | 82.67% | 93.21% |
| Offset drift 2 pp | 73.33% | 84.99% | 77.00% | 93.25% |
| One extra interface | 26.98% | 31.88% | 93.80% | 94.92% |
| Two interfaces | 6.64% | 7.18% | 93.42% | 94.70% |
| Two interfaces plus Gaussian 1 pp | 6.65% | 7.12% | 92.60% | **94.50%** |
| Same noisy scan after exact calibration | 89.57% | 93.54% | 91.53% | 94.53% |

**Calibration is a strong control.** With the simulated loss known exactly and no detector noise, dividing by the throughput restored the default to 93.32%. Additive noise gets amplified by this division. With 1 pp noise, assuming index 1.45 instead of 1.50 reduced the calibrated default to 81.20%. The mixed model needed no calibration to reach 94.50% on the same noisy scans.

The mixed CNN recovered 4,735 clean gratings versus 4,666 for the default, a paired difference of +1.38 pp (approximate 95% interval +0.62 to +2.14 pp). Clean MAE was slightly higher, 4.68 versus 4.64 nm. The 2 pp Gaussian training run had 4.54 nm MAE. Removing training noise gave 92.72% clean and 61.10% at 5 pp Gaussian test noise. The [archived ensemble](results/ensemble.csv) remains strongest on clean scans at 95.72% and 3.63 nm MAE. It fell to 8.07% under two extra interfaces plus 1 pp noise.

![Equal-magnitude error shapes for the saved example](results/artifacts.png)

In a [separate magnitude-matched check](results/matched_noise.csv), at mean input RMS error of 1.96 pp the default CNN passed 90.46% with independent noise, 73.96% with trace offsets, 68.58% with partial Fresnel loss and 66.62% with uniform attenuation. The model is sensitive to systematic loss even when it has no angle dependence.

## Reducing wavelength versus angular sampling

Both axes retain their endpoints, 500–1,700 nm and 0–80°. A reading is one transmission fraction for one wavelength, angle and polarization. The frozen column uses linear interpolation back to the full grid. Retrained models receive only the remaining points.

The [resolution sweep](../resolution/README.md#experiment) reused all six clean seed-71 results in the retrained column, including the 61 × 9 reference. Count them once across the two studies. The frozen-model and noisy-input columns here test different conditions.

| Wavelengths × angles | TE + TM readings | Frozen CNN | Retrained CNN | Clean MAE | Retrained with 2 pp noise at test |
|---|---:|---:|---:|---:|---:|
| 61 × 9 | 1,098 | 93.30% | 93.32% | 4.64 nm | 90.72% |
| 61 × 5 | 610 | 85.78% | **93.24%** | 4.90 nm | 88.62% |
| 31 × 9 | 558 | 79.26% | 91.78% | 5.44 nm | 87.93% |
| 61 × 3 | 366 | 38.32% | 89.88% | 5.53 nm | 83.83% |
| 21 × 9 | 378 | 54.86% | 86.08% | 6.88 nm | 81.51% |
| 31 × 5 | 310 | 69.90% | 89.40% | 6.15 nm | 82.31% |

Five angles (0°, 20°, 40°, 60°, 80°) use **44.4% fewer readings** and lose 0.08 pp at ±20 nm (paired 95% interval −0.86 to +0.70 pp). At ±10 nm the rate fell from 73.36% to 70.48%. For nearly equal budgets, 61 × 3 beat 21 × 9 by 3.80 pp (95% interval +2.70 to +4.90). The numbers describe this architecture and these grids. The CNN convolves along wavelength and uses each polarization-angle pair as a channel. Changing the angle count also changes the first layer's parameter count. The frozen CPU and original CUDA baselines differ by one borderline grating. Reading counts do not establish an acquisition time saving.

## Files and use

[Training, optical assumptions and reproduction](protocol.md) · [All scores](results/summary.csv) · [Results by fold](results/folds.csv) · [Paired comparisons](results/paired.csv) · [Validation checks](results/validation.csv) · [Interpolation controls](interpolation/README.md)

The NPZ files in [results](results/) contain per-condition predictions indexed by draw, geometry ID and dimension. From the repository root, check all 110 model and condition pairs and their fold summaries on CPU.

```sh
python -m pip install -r experiments/requirements.txt
python -m experiments.noise_augmentation.verify
```

To run inference, first [train the models](protocol.md#reproduction). Training generates the 15 baseline and 45 experiment checkpoints locally. After training, the following commands also verify the checkpoint splits and run a simulated example from fold 1.

```sh
python -m experiments.noise_augmentation.verify --checkpoints
python -m experiments.noise_augmentation.predict experiments/sparse_cnn/example.npz --model mixed --fold 1
python -m experiments.noise_augmentation.predict experiments/sparse_cnn/example.npz --model ang5 --fold 1
```

The original mixed model estimated approximately 484 nm period, 280 nm width and 951 nm height for grating 2010. Its simulated dimensions are 468, 275 and 953 nm. Estimates can change after retraining.
