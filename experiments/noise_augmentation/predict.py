"""Use a trained single CNN on paired TE/TM measurements, with optional calibration."""
import argparse
from pathlib import Path
import numpy as np
import torch
from experiments.sparse_cnn.train import Direct, decode, ROOT as ORIGINAL
from .optics import throughput
from .train_grid import GRIDS, RUNS


@torch.inference_mode()
def predict(te, tm, model, fold, faces=0, index=1.5):
    sw, sa = GRIDS.get(model, (1,1))
    shape = (1+60//sw,1+8//sa)
    if te.shape != tm.shape or te.ndim != 2:
        raise ValueError("Supply two wavelength-first arrays with the same shape.")
    if te.shape == (601,81):
        te, tm = te[::10,::10], tm[::10,::10]
    if te.shape == (61,9):
        te, tm = te[::sw,::sa], tm[::sw,::sa]
    if te.shape != shape or not np.isfinite([te,tm]).all():
        raise ValueError(f"Expected finite {shape} transmission fractions for {model}.")
    x = torch.from_numpy(np.stack((te,tm),axis=-1).astype("float32")).reshape(1,shape[0],-1)
    if faces:
        if index <= 1:
            raise ValueError("The window index must be greater than 1.")
        x /= throughput(index,faces,torch.deg2rad(torch.linspace(0.,80.,shape[1])))
    root = ORIGINAL if model == "default" else RUNS/model
    state = torch.load(root/"sparse_71"/f"fold{fold}"/"best.pt",map_location="cpu",weights_only=True)
    net = Direct(state["channels"],state["settings"]["width"])
    net.load_state_dict(state["weights"])
    net.eval()
    return decode(net((x-state["centers"][0])/state["scales"][0]))[0].numpy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file",type=Path)
    parser.add_argument("--model",choices=["default","none","gauss2","fresnel","mixed",
                        "wl31","wl21","ang5","ang3","both"],default="default")
    parser.add_argument("--fold",type=int,choices=range(1,6),required=True)
    parser.add_argument("--correct-faces",type=int,choices=[0,1,2],default=0)
    parser.add_argument("--index",type=float,default=1.5)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with np.load(args.file,allow_pickle=False) as f:
        p,w,h = predict(f["TE"],f["TM"],args.model,args.fold,args.correct_faces,args.index)
    print(f"Period {p:.2f} nm, width {w:.2f} nm, height {h:.2f} nm")
