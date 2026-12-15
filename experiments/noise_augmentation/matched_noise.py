"""Separate distortion structure from its magnitude, with per-grating matched RMS."""
import numpy as np
import pandas as pd
import torch
from experiments.sparse_cnn.train import DATA, STAGE
from experiments.shared.cv_split import fold_ids
from .test_scans import OUT, predict, get_models
from .optics import throughput, angles


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    x = torch.from_numpy(np.stack([np.load(STAGE/f"sparse_{p}.npy").reshape(-1,61,9)
                                 for p in ("TE","TM")],axis=-1).reshape(-1,61,18))
    y = torch.from_numpy(np.load(DATA/"ids.npz")["geometry"]).float()
    loss = 1 - throughput(1.5,2,angles("cpu"))
    rows = []
    for f,tr,va,te in fold_ids(5000):
        nets = get_models("default",f,tr,va,te,"cpu")
        q = x[te]
        def rms(a):
            return a.square().mean((1,2),keepdim=True).sqrt()
        g = torch.Generator().manual_seed(191+f)
        direction = -loss*q
        noise = torch.randn(q.shape,generator=g)
        trace = torch.randn((len(te),1,18),generator=g)
        # One random direction per grating, scaled identically for all severities.
        for fraction in [0.,.05,.10,.25,.5,1.]:
            mag = rms(direction)*fraction
            for key, artifact in [("window",direction*fraction),("independent",noise/rms(noise)*mag),
                                  ("trace",trace/rms(trace)*mag),("flat_loss",-q/rms(q)*mag)]:
                torch.testing.assert_close(rms(artifact),mag,atol=1.e-6,rtol=1.e-5)
                p = predict(nets,q+artifact)
                e = (p-y[te]).abs()
                rows.append(dict(fold=f,loss_fraction=fraction,artifact=key,
                            mean_rms_pp=100*mag.mean().item(),mae_nm=e.mean().item(),
                            pass20=100*(e.max(1).values<=20).float().mean().item()))
        print("Checked fold",f,flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(OUT/"matched_noise_folds.csv",index=False)
    s = d.groupby(["loss_fraction","artifact"])[["mean_rms_pp","pass20","mae_nm"]].mean()
    s.to_csv(OUT/"matched_noise.csv")
    print(s.round(3).to_string())


if __name__ == "__main__":
    main()
