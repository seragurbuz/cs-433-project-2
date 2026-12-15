# Dense MLP robustness on simulated gratings

These [archived CPU results](https://github.com/seragurbuz/cs-433-project-2/blob/5e60f6db68214000e52afe921bba5a1b2e65c5a5/dense_mlp/README.md) use the same 500 held-out gratings and [epoch-100 checkpoint](artifacts/epoch_100.pt). The [reproduction commands](README.md#run-the-robustness-sweeps) vary one measurement condition at a time. Compare each sweep with its own clean or finest-grid row because the search coordinates differ.

All errors are in nm. Overall mean absolute error (MAE) averages period, ridge width and height errors. A grating passes only when **all three** errors fall within the stated tolerance.

## Pixel noise and gain

[Pixel noise](evaluate_noise.py) adds independent Gaussian noise to each TE and TM reading. A standard deviation of 0.010 is one percentage point of transmission. Gain uses one Gaussian multiplier per grating with mean 1, shared across both polarizations, wavelengths and angles. The scans remain unclipped. Values show mean ± sample standard deviation over seeds 0–4. A dash indicates a rate the original study did not report.

| Condition | Period MAE | Width MAE | Height MAE | Overall MAE | Within 5 nm (%) | Within 10 nm (%) |
|---|---:|---:|---:|---:|---:|---:|
| Clean | 2.231 | 0.751 | 1.246 | 1.409 | 88.60 | 95.60 |
| Pixel noise, σ = 0.001 | 2.179 ± 0.044 | 0.704 ± 0.020 | 1.176 ± 0.049 | 1.353 ± 0.033 | — | 96.28 ± 0.36 |
| Pixel noise, σ = 0.005 | 2.305 ± 0.110 | 0.775 ± 0.087 | 1.209 ± 0.065 | 1.430 ± 0.069 | — | 96.00 ± 0.55 |
| Pixel noise, σ = 0.010 | 2.294 ± 0.187 | 0.757 ± 0.104 | 1.176 ± 0.056 | 1.409 ± 0.097 | 88.24 ± 0.86 | 96.12 ± 0.58 |
| Relative gain, σ = 1% | 3.070 ± 0.087 | 1.124 ± 0.080 | 1.916 ± 0.112 | 2.036 ± 0.083 | 81.32 ± 1.20 | 91.48 ± 1.01 |
| Relative gain, σ = 2% | 4.207 ± 0.137 | 1.735 ± 0.088 | 2.962 ± 0.166 | 2.968 ± 0.066 | 77.96 ± 0.38 | 86.72 ± 1.10 |

## Calibration offsets

[Calibration](evaluate_calibration.py) shifts the physical sampling points while the model sees their nominal coordinates. Both maps use linear interpolation on the interior grid of 1,002–1,598 nm and 1–49°. Period bias is the mean predicted period minus the true period. Overall MAE rose from 1.410 nm to 1.896 nm at +2 nm wavelength offset and 2.042 nm at −0.5° angle offset.

| Wavelength offset (nm) | Angle offset (°) | Period MAE | Width MAE | Height MAE | Period bias | Within 5 nm | Within 10 nm |
|---:|---:|---:|---:|---:|---:|---:|---:|
| +0 | +0 | 2.245 | 0.718 | 1.268 | -0.411 | 438/500 | 480/500 |
| -2 | +0 | 2.444 | 1.004 | 1.755 | +0.708 | 433/500 | 479/500 |
| -0.5 | +0 | 2.204 | 0.750 | 1.241 | -0.175 | 448/500 | 479/500 |
| +0.5 | +0 | 2.251 | 0.709 | 1.217 | -0.581 | 447/500 | 481/500 |
| +2 | +0 | 2.836 | 1.134 | 1.717 | -1.648 | 429/500 | 478/500 |
| +0 | -0.5 | 3.628 | 1.103 | 1.396 | -2.434 | 417/500 | 474/500 |
| +0 | -0.1 | 2.230 | 0.704 | 1.178 | -0.688 | 446/500 | 481/500 |
| +0 | +0.1 | 2.237 | 0.680 | 1.148 | +0.004 | 446/500 | 482/500 |
| +0 | +0.5 | 3.362 | 0.882 | 1.381 | +1.593 | 425/500 | 480/500 |

## Sampling density

[Subsampling](evaluate_resolution.py) keeps the same coordinates in the training reference maps and test scans. The wavelength sweep retains all 51 angles and uses fixed physical wavelength steps of 40, 8 and 24 nm for candidate generation, ranking and refinement. The angle sweep retains all 301 wavelengths and uses a common 10° grid for those three stages. Both sweeps sample 192 available coordinates per optimizer step.

| Wavelength step | Wavelengths | Period MAE | Width MAE | Height MAE | Overall MAE | Within 5 nm | Within 10 nm |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 nm | 301 | 2.249 | 0.741 | 1.278 | 1.423 | 442/500 | 477/500 |
| 4 nm | 151 | 2.191 | 0.693 | 1.205 | 1.363 | 447/500 | 478/500 |
| 8 nm | 76 | 2.230 | 0.675 | 1.154 | 1.353 | 436/500 | 480/500 |

| Angle step (°) | Angles | Period MAE | Width MAE | Height MAE | Overall MAE | Within 5 nm | Within 10 nm |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 51 | 2.589 | 0.776 | 1.264 | 1.543 | 438/500 | 476/500 |
| 2 | 26 | 2.643 | 0.771 | 1.283 | 1.566 | 438/500 | 474/500 |
| 5 | 11 | 2.583 | 0.792 | 1.360 | 1.578 | 436/500 | 475/500 |

## Spectral blur

[Gaussian blur](evaluate_blur.py) averages transmission along wavelength at each angle. Its full width at half maximum (FWHM) varies while the 2 nm step and all 51 angles stay fixed. The filter uses 14 native samples beyond each edge to avoid padding. The training reference maps remain sharp.

| FWHM (nm) | Period MAE | Width MAE | Height MAE | Overall MAE | Within 5 nm | Within 10 nm |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 2.231 | 0.751 | 1.246 | 1.409 | 443/500 | 478/500 |
| 2 | 2.126 | 0.658 | 1.117 | 1.300 | 445/500 | 483/500 |
| 4 | 2.355 | 0.848 | 1.170 | 1.458 | 449/500 | 481/500 |
| 8 | 2.036 | 0.667 | 1.120 | 1.274 | 451/500 | 484/500 |
| 16 | 2.280 | 0.704 | 1.204 | 1.396 | 444/500 | 479/500 |

At 16 nm FWHM, the 90th percentile of height error rose from 2.622 to 2.933 nm. Five gratings passed at 10 nm only on the clean scans, and six passed only after blurring.
