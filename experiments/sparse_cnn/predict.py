"""Predict dimensions from raw, paired zeroth-order transmission maps, without geometry inputs."""
import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.sparse_cnn.train import Direct, ROOT, decode

SEEDS = (71, 72, 73)


class Predictor:
    def __init__(self, folder="fold1", device=None, seeds=SEEDS):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.models = []
        for seed in seeds:
            path = ROOT / f"sparse_{seed}" / folder / "best.pt"
            state = torch.load(path, map_location="cpu", weights_only=True)
            assert state["settings"]["mode"] == "sparse" and state["channels"] == [18]
            net = Direct([18], state["settings"]["width"])
            net.load_state_dict(state["weights"])
            net = net.to(self.device, memory_format=torch.channels_last).eval()
            self.models.append((net,state["centers"][0].to(self.device),state["scales"][0].to(self.device)))

    @torch.inference_mode()
    def estimates(self, x):
        """Tensor input [batch,61,18], interleaved TE,TM at each angle. Returns [members,batch,3]."""
        return torch.stack([decode(net((x-center)/scale)) for net,center,scale in self.models])

    def predict(self, te, tm):
        """Input shape (...,61,9) or (...,601,81), wavelength first. Output (...,3) in nm."""
        a,b = np.asarray(te),np.asarray(tm)
        if a.shape != b.shape or a.shape[-2:] not in ((61,9),(601,81)):
            raise ValueError("Expected matching TE and TM grids, each 61x9 or 601x81")
        if a.shape[-2:] == (601,81):
            a,b = a[...,::10,::10],b[...,::10,::10]
        data = np.stack((a,b),axis=-1).astype(np.float32).reshape(-1,61,18)
        if not np.isfinite(data).all() or data.min() < -.001 or data.max() > 1.001:
            raise ValueError("Input must be finite, unscaled transmission fractions")
        x = torch.as_tensor(data,device=self.device)
        out = torch.cat([self.estimates(batch).mean(0) for batch in x.split(200)]).cpu().numpy()
        return out.reshape(*a.shape[:-2],3)


def combine_estimates(cnn, local, limit=False):
    if not limit:
        return (cnn+local)/2
    # Limit how far the local method can move each CNN estimate to half the 20 nm tolerance.
    result=cnn+.5*np.clip(local-cnn,-20.,20.)
    p=result[...,0]
    result[...,1]=np.clip(result[...,1],np.maximum(.2*p,60),np.minimum(.8*p,p-60))
    return result


class Combined:
    """Average the three-network predictor and a local image regressor, optionally limiting corrections."""
    def __init__(self, fold=1, device=None, limit=False):
        from experiments.sparse_cnn.local.inference import load_model
        self.cnn=Predictor(f"fold{fold}",device=device)
        self.local=load_model(fold)
        self.limit=limit

    def predict(self, te, tm):
        from threadpoolctl import threadpool_limits
        pred=self.cnn.predict(te,tm)
        pair=np.stack((te,tm),axis=-3)
        if pair.shape[-2:] == (601,81):
            pair=pair[...,::10,::10]
        with threadpool_limits(limits=2):
            local=self.local.predict(pair.reshape(-1,2,61,9))
        return combine_estimates(pred,local.reshape(pred.shape),self.limit)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("file",type=Path,help="NPZ with TE and TM arrays of shape (61,9) or (601,81)")
    cli.add_argument("--fold",type=int,choices=range(1,6),default=1)
    cli.add_argument("--combined",action="store_true")
    cli.add_argument("--limited",action="store_true",help="Include local predictions with a capped correction")
    args = cli.parse_args()
    model=Combined(args.fold,limit=args.limited) if args.combined or args.limited else Predictor(f"fold{args.fold}")
    with np.load(args.file,allow_pickle=False) as f:
        print(model.predict(f["TE"],f["TM"]))
