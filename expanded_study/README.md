# Prepare the CNN images

The [pinned rectangular ridge dataset](https://huggingface.co/datasets/phdmustafayucel/rectangular_ridges/tree/b97d341ca60ad8731686161b962da9525164ec69) contains 5,000 grating geometries and two polarizations for each. The small sample in the repository's `Dataset` folder is insufficient for full training. From the repository root, run the following commands to obtain both polarizations and prepare the arrays. The download requires substantial disk space.

```powershell
python -m pip install huggingface_hub
hf download phdmustafayucel/rectangular_ridges --repo-type dataset --revision b97d341ca60ad8731686161b962da9525164ec69 --include "aSiH/T*/*" --local-dir raw_gratings
python -m expanded_study.prepare --source raw_gratings
```

If you already have `sparse_TE.npy` and `sparse_TM.npy` in the same row order, use `python -m expanded_study.prepare --staging path/to/staging` instead. Both routes verify the geometry and the two float32 arrays against SHA-256 fingerprints from the training run.

The [preparation script](prepare.py) uses the geometry order in [data/ids.npz](data/ids.npz) to match the two polarizations by period, width and height. For each raw archive it verifies the geometry, material, polarization, diffraction orders and optical axes. It extracts order-zero transmission from `T_orders` every tenth wavelength and angle, yielding 61 wavelengths (500–1,700 nm in 20 nm steps) by nine angles (0–80° in 10° steps). Each row of the resulting array contains 549 values in wavelength-major order.

The script writes `data/staging/sparse_TE.npy`, `data/staging/sparse_TM.npy` and a compact `data/arrays.npz` containing both sparse arrays and the keys from `ids.npz`. The archived split keys support the older data loader. The five-fold results use [cv_split.py](cv_split.py) to allocate 3,900 training, 100 validation and 1,000 test gratings in each fold. The standalone CNN prediction example uses only the shipped weights and example scans.
