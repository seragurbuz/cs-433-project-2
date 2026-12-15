"""Evaluate reduced sampling at inference only, with frozen full-grid CNNs."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from experiments.noise_augmentation.train_grid import GRIDS, project
from experiments.noise_augmentation.test_scans import get_models
from experiments.sparse_cnn.evaluate import read, summarize
from experiments.sparse_cnn.predict import SEEDS
from experiments.sparse_cnn.train import ROOT, STAGE, DATA, decode
from experiments.shared.cv_split import fold_ids

OUT = Path(__file__).resolve().parent


def restore(x, name):
    small = project(x, name)
    n, w, a = small.shape
    z = small.reshape(n, w, a//2, 2).permute(0, 3, 1, 2)
    z = F.interpolate(z, (61, 9), mode="bilinear", align_corners=True)
    restored = z.permute(0, 2, 3, 1).reshape(n, 61, 18)
    torch.testing.assert_close(project(restored, name), small, rtol=0, atol=1e-6)
    return restored


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    y = np.load(DATA / "ids.npz")["geometry"].astype(float)
    assert len(np.unique(y, axis=0)) == len(y) == 5000
    x = torch.from_numpy(np.stack([np.load(STAGE / f"sparse_{p}.npy").reshape(-1,61,9)
                                   for p in ("TE", "TM")], axis=-1).reshape(-1,61,18))
    scores, checks, cases, covered = [], [], {}, []
    for fold, train, val, test in fold_ids(len(y)):
        covered.extend(test)
        np.testing.assert_array_equal(np.sort(np.r_[train,val,test]), np.arange(5000))
        models = get_models("ensemble", fold, train, val, test, "cpu")
        for name, (dw, da) in GRIDS.items():
            z = restore(x[test], name)
            predictions = torch.stack([
                torch.cat([decode(net((batch - center) / scale)) for batch in z.split(128)])
                for net, center, scale in models
            ]).numpy()
            assert np.isfinite(predictions).all()
            if name == "full":
                for s, pred in zip(SEEDS, predictions, strict=True):
                    path = ROOT / f"sparse_{s}" / f"fold{fold}"
                    archive = read(path / "test.csv", fold, test)
                    # Archived CUDA execution enables TF32. Audit CPU deviations explicitly.
                    delta = abs(archive-pred)
                    checks.append(dict(fold=fold, seed=s, max_abs_nm=delta.max(), mean_abs_nm=delta.mean()))
                    assert delta.mean() < .1 and delta.max() < 1.
            for label, pred in (("sparse_71", predictions[0]), ("cnn_average", predictions.mean(0))):
                err = abs(pred-y[test])
                cases.setdefault((label,name), []).append(err)
                scores.append(dict(grid=name, wavelengths=1+60//dw, angles=1+8//da,
                                   **summarize(fold,label,err)))
        print(f"Checked fold {fold}", flush=True)
    np.testing.assert_array_equal(np.sort(covered), np.arange(5000))
    for (label, name), errs in cases.items():
        dw, da = GRIDS[name]
        scores.append(dict(grid=name, wavelengths=1+60//dw, angles=1+8//da,
                           **summarize("all",label,np.concatenate(errs))))
    scores = pd.DataFrame(scores)
    scores.to_csv(OUT / "summary.csv", index=False)
    pd.DataFrame(checks).to_csv(OUT / "checks.csv", index=False)
    print(scores.query("fold == 'all'")[["grid","model","mae_nm","percent_20"]].to_string(index=False))
    print("Max absolute CPU vs archive difference in nm",max(c["max_abs_nm"] for c in checks))


if __name__ == "__main__":
    main()
