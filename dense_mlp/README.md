# Dense MLP for rectangular grating recovery

This folder contains the **final checkpoint from epoch 100**. Its 50,562-parameter network takes period, width as a fraction of period, height, wavelength and angle as inputs. Four dense layers of 128 SiLU units predict the zeroth-order transmitted fractions for TE and TM. To recover an unknown grating, the inverse solver tries candidate geometries, compares the predicted transmission with both scans, and refines the best fit.

## Run the checkpoint

Run these commands from the repository root. The experiment used Python 3.14.3 and PyTorch 2.11.0 with CUDA 13.0. Inference supports CPU and CUDA. Reproducing training requires a CUDA-enabled PyTorch installation.

```sh
python -m pip install -r dense_mlp/requirements.txt
python -m dense_mlp.predict --point 710 257 145 1300 20
```

The example predicts transmission at 1,300 nm and 20° for a grating with period 710 nm, width 257 nm and height 145 nm. It uses just the [shipped checkpoint](artifacts/epoch_100.pt). Expected transmitted fractions are approximately **0.4603 TE** and **0.9779 TM**.

## Prepare the paired scans

Inverse fitting, evaluation and training use the full 5,000-grating simulation release. Download the pinned revision and prepare it once. The first command installs the dataset download CLI.

```sh
python -m pip install huggingface_hub
hf download phdmustafayucel/rectangular_ridges --repo-type dataset --revision b97d341ca60ad8731686161b962da9525164ec69 --include "aSiH/T*/*" --local-dir raw_gratings
python -m dense_mlp.prepare --source raw_gratings --output data
```

Preparation checks grating identities and transmission array fingerprints, extracts wavelengths 1,000–1,600 nm and incidence angles 0–50°, and writes `geometry.npy`, `TE.npy` and `TM.npy`. Each polarization map has 301 wavelengths and 51 angles. [Pinned dataset](https://huggingface.co/datasets/phdmustafayucel/rectangular_ridges/tree/b97d341ca60ad8731686161b962da9525164ec69)

## Infer dimensions, evaluate or retrain

Estimate period, width and height in nm from a pair of native TE and TM files for the same grating. The example uses a held-out geometry. The solver uses only training scans in its reference library.

```sh
python -m dense_mlp.predict --scans raw_gratings/aSiH/TE/aSiH_TE_g0154_P685_w216_h229.npz raw_gratings/aSiH/TM/aSiH_TM_g0154_P685_w216_h229.npz --data data
```

To evaluate the saved model on the original 500 test gratings, or train a fresh model on the original split, run the corresponding command.

```sh
python -m dense_mlp.evaluate --data data --output runs/test_predictions.csv
python -m dense_mlp.train --data data --output runs/dense_mlp
```

The training run uses 4,000 training gratings, 500 validation gratings and 500 test gratings. Each of the 100 epochs visits every training grating and optical coordinate once. The batch size is 3,072 paired transmission samples. AdamW minimizes the joint mean squared error, with a cosine learning-rate schedule from 0.0017 to 0.000102. The trainer resumes from the latest checkpoint in its output directory. A fresh run writes the requested final weights to `runs/dense_mlp/checkpoints/epoch_100.pt`.

## Held-out performance at epoch 100

| Result on 500 simulated gratings | Value |
|---|---:|
| All three dimensions within ±5 nm | 447/500 (89.4%) |
| All three dimensions within ±10 nm | 481/500 (96.2%) |
| All three dimensions within ±20 nm | 496/500 (99.2%) |
| Mean absolute error across all three dimensions | 1.47 nm |
| Period / width / height mean absolute errors | 2.34 / 0.86 / 1.20 nm |

The inverse search samples optical coordinates in batches. The evaluation command preserves the archived test order. An individual scan fitted separately can give a slightly different estimate.

[Split IDs](artifacts/split.npz) · [Run settings](artifacts/config.json) · [Training history](artifacts/history.csv) · [Test predictions](artifacts/test_predictions.csv) · [Full epoch-100 metrics and checkpoint SHA-256](artifacts/metrics.json)
