# CNN robustness protocol

## Baselines and splits

The reference single network uses [the training script's default configuration](../sparse_cnn/train.py) with seed 71, 48 convolutional channels, 250 epochs, peak learning rate 0.0018, batch size 156 and Gaussian input noise with standard deviation 0.006 in transmission units. The [three-model predictor](test_scans.py) averages seeds 71, 72 and 73. We also evaluate that predictor under artifacts and interpolation. All new fits use one CNN per fold, with the default architecture and training schedule. The input channel count varies with the number of angles.

The [fixed five folds](../shared/cv_split.py) each contain 3,900 training, 100 validation and 1,000 held-out a-Si:H gratings. Both polarizations stay together. Each of the 5,000 simulated gratings is scored on its held-out fold once per condition and noise realization. The models select the epoch with the lowest clean validation mean absolute error (MAE), evaluated every ten epochs. Means and scales are computed on clean training data alone. Stochastic perturbations are refreshed for each training batch. The old weights and project directories are unchanged.

Success means the maximum of the three absolute errors in period, ridge width and height is at most 20 nm. MAE averages all three absolute errors. The results also include simultaneous 5 nm and 10 nm tolerances. Each random test condition uses three draws per grating, paired across models by fold and seed. Test draws are averaged at the grating level. The paired 95% intervals use the normal approximation for the mean within-grating difference across 5,000 geometries, with the fitted networks held fixed. They omit uncertainty from retraining and repeated use of the dataset. Differences between individual training runs also include training randomness.

## What changed in the scans

The inputs are unrendered zeroth-order TE and TM power fractions, wavelength first. One transmission percentage point (pp) equals 0.01 on this scale. Perturbations are applied in transmission units before the CNN's standardization. The stored geometry labels stay unchanged. We allow out-of-range noisy readings to avoid clipping bias and to follow the original Gaussian augmentation convention. The simulated error levels illustrate sensitivity and have no laboratory calibration.

| Condition | Definition |
|---|---|
| Independent Gaussian | Add zero-mean normal noise at each pixel, with standard deviation 0.4, 1, 2 or 5 pp |
| Independent uniform | Add a centered uniform deviate with standard deviation 2 pp |
| Photon counting | Draw a Poisson count with mean 625 times the transmission fraction and divide by 625. The standard deviation is 2 pp at full transmission and decreases with signal |
| Trace gain | Multiply each angle and polarization trace by a random gain with mean 1 and standard deviation 0.05, constant over wavelengths |
| Trace offset | Add one random zero-mean offset with standard deviation 2 pp per angle and polarization, constant over wavelengths |
| Fresnel | Apply a polarization- and angle-dependent extra loss, detailed below. In noisy tests add detector noise with standard deviation 1 pp afterward |

### Fresnel artifact

We used the power reflectances of an ideal uncoated interface from air into a transparent medium, with TE as s and TM as p. The angle in the medium follows Snell's law. Multiplying by (1 − R) once models an extra single-interface loss. Squaring that factor models a parallel window with the return reflections excluded. The independent multiplicative factor is an approximation for a separate optical path. It leaves the sample's simulated material response and angle grid intact. See [Fresnel equations, RP Photonics Encyclopedia, Rüdiger Paschotta](https://www.rp-photonics.com/fresnel_equations.html) and the [implementation](optics.py).

Tests use index 1.50. A single face transmits 96% at normal incidence and about 46% TE / 76% TM at 80°. The two-face case is deliberately severe. No absorption, dispersion, coherent multiple reflections, sample coupling or grating re-simulation is included. Corrected inputs divide the measured power by the known throughput. The mismatch test assumes index 1.45 during correction. Dividing by a small gain also amplifies additive detector noise. Perfect recovery without noise is an arithmetic check.

### Training variants

* **None** removes training noise. **Gauss2** increases its standard deviation from 0.6 to 2 pp.
* **Fresnel** keeps the default 0.6 pp Gaussian noise. Each sample independently has no added reflection loss with probability 50%, one interface with probability 25%, or two with probability 25%. Each draw uses an index uniformly distributed from 1.35 to 1.65.
* **Mixed** uses the same reflection distribution. Its Gaussian standard deviation varies uniformly from 0.4 to 2 pp. Each scan also has a 25% chance of trace gain drift, 25% chance of a trace offset, and 50% chance of neither.

### Matched noise check

The [secondary control](matched_noise.py) imposes the same root mean square (RMS) change on each grating under four perturbation shapes. For a given grating the reference is a fixed fraction of the two-face error, and the other three perturbations are rescaled to that RMS. One fixed draw per grating is used here. A 25% residual is an interpolation between zero and full loss, not a physical change to the refractive index. CPU inference gives 93.30% on clean images, one grating different from the archived CUDA result due to numerical precision.

## Resolution

The default 61 × 9 grid spans 500–1,700 nm every 20 nm and 0–80° every 10°. Reductions retain the original endpoints by taking every second or third wavelength and every second or fourth angle. We keep both polarizations. There is no averaging or low-pass filter. This tests fewer samples, with no measured instrument speedup. The separate [frozen-model control](interpolation/README.md) linearly interpolates the smaller grid back to 61 × 9 before inference. The newly trained models use only the retained points, with interleaved TE/TM channels and the same adaptive pooling and output head.

## Reproduction

Run from the project root. For offline verification use the [quick start](README.md#files-and-use). To regenerate the scores from raw maps, install the [experiment requirements](../requirements.txt) with a CUDA build of PyTorch and follow [the data preparation instructions](../shared/README.md). This experiment uses the 5,000-grating rectangular ridges release and the 500–1,700 nm grid.

The first three commands generate the 15 baseline checkpoints. The grid and artifact trainers produce 45 more under `experiments/noise_augmentation/runs/`. These commands reuse existing checkpoints by default and regenerate prediction tables and plots. GPU precision and random training can affect individual estimates.

```powershell
python -B -m experiments.sparse_cnn.train
python -B -m experiments.sparse_cnn.train --seed 72 --width 64 --epochs 400 --noise 0.004
python -B -m experiments.sparse_cnn.train --seed 73 --epochs 350 --noise 0.008 --lr 0.0014
python -B -m experiments.noise_augmentation.train_grid
python -B -m experiments.noise_augmentation.train_artifacts
python -B -m experiments.noise_augmentation.test_scans default ensemble wl31 ang5 wl21 ang3 both none gauss2 fresnel mixed
python -B -m experiments.noise_augmentation.interpolation.run
python -B -m experiments.noise_augmentation.matched_noise
python -B -m experiments.noise_augmentation.show_artifacts
python -B -m experiments.noise_augmentation.report
python -B -m experiments.noise_augmentation.verify --checkpoints
```

To use a model, supply an NPZ with TE and TM arrays on the trained grid or a 61 × 9 or 601 × 81 map for each. Arrays must span the same physical axes. Use the grating's held-out fold for existing dataset examples. The optional flags `--correct-faces 2 --index 1.5` apply known calibration only when the extra artifact is present.

```powershell
python -B -m experiments.noise_augmentation.predict experiments/sparse_cnn/example.npz --model ang5 --fold 1
python -B -m experiments.noise_augmentation.predict experiments/sparse_cnn/example.npz --model fresnel --fold 1
```
