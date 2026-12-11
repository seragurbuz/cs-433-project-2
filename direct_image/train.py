"""Direct spectrum-to-geometry CNNs. No simulation, reference search or iterative inversion."""
import argparse
import csv
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from expanded_study.cv_split import fold_ids

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "expanded_study/data"
STAGE = DATA / "staging"
BATCH = 156
NAMES = ("period", "width", "height")


def load(mode):
    y = np.load(DATA / "ids.npz")["geometry"].astype(np.float32)
    sparse = np.stack([np.load(STAGE / f"sparse_{p}.npy").reshape(len(y), 61, 9)
                       for p in ("TE","TM")], axis=-1).reshape(len(y), 61, 18)
    if mode != "sparse":
        raise ValueError("The saved CNNs use the 61 by 9 grid only.")
    return [torch.as_tensor(sparse,device="cuda")], torch.as_tensor(y,device="cuda")


class Block(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.fn = nn.Sequential(nn.Conv2d(c,c,(1,3),padding=(0,1)), nn.SiLU(),
                                nn.Conv2d(c,c,(1,3),padding=(0,1)))
    def forward(self,x):
        return x + .35*self.fn(x)


class Encoder(nn.Module):
    def __init__(self,channels,c):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(channels,c,(1,5),padding=(0,2)), nn.SiLU(),
            Block(c), Block(c), nn.AvgPool2d((1,2)), Block(c), Block(c),
            nn.Conv2d(c,c,(1,3),padding=(0,1)), nn.SiLU())
    def forward(self,x):
        x = x.transpose(1,2).unsqueeze(2).contiguous(memory_format=torch.channels_last)
        z = self.net(x)
        # Pool into six contiguous wavelength bands, keeping the endpoints.
        return F.adaptive_avg_pool2d(z,(1,6)).flatten(1)


class Direct(nn.Module):
    def __init__(self,channels,c):
        super().__init__()
        self.encoders=nn.ModuleList([Encoder(n,c) for n in channels])
        self.head=nn.Sequential(nn.Linear(6*c*len(channels),128),nn.SiLU(),nn.Linear(128,64),
                                nn.SiLU(),nn.Linear(64,3))
    def forward(self,*inputs):
        return self.head(torch.cat([m(x) for m,x in zip(self.encoders,inputs,strict=True)],dim=1))


def decode(pred):
    p = (pred[:,0]*225+600).clamp(200,1000)
    fill = (pred[:,1]*.17+.5).clamp(.2,.8)
    width = torch.minimum((p*fill).clamp_min(60), p-60)
    return torch.stack((p,width,(pred[:,2]*320+650).clamp(100,1200)),dim=1)


def encode(y):
    p,w,h=y.T
    return torch.stack(((p-600)/225,(w/p-.5)/.17,(h-650)/320),dim=1)


def stats(pred,y):
    err = (pred-y).abs()
    return [err.mean().item(), *((err.amax(1)<=t).sum().item() for t in (5,10,20,50))]


def train(xs,y,fold,train_ids,val_ids,test_ids,args):
    target_nm = getattr(args, "target_tolerance_nm", None)
    if target_nm is not None and (target_nm not in (5, 10) or args.joint_weight <= 0):
        raise ValueError("Target-specific training requires 5 or 10 nm and a positive joint weight")
    out=ROOT / f"{args.mode}_{args.seed}" / f"fold{fold}"
    out.mkdir(parents=True,exist_ok=True)
    checkpoint=out / "best.pt"
    train_idx,valid,test=[torch.as_tensor(a, device="cuda") for a in (train_ids,val_ids,test_ids)]
    assert len(set(np.r_[train_ids,val_ids,test_ids]))==5000 and len(train_ids)==3900
    assert len(train_ids)%BATCH==0
    torch.manual_seed(args.seed)
    centers=[x[train_idx].mean(0) for x in xs]
    scales=[x[train_idx].std(0).clamp_min(.025) for x in xs]
    norm=[(x-m)/s for x,m,s in zip(xs,centers,scales,strict=True)]
    targets=encode(y)
    chans=[x.shape[2] for x in xs]
    model=Direct(chans,args.width).to("cuda",memory_format=torch.channels_last)
    start=time.perf_counter()
    if not checkpoint.exists():
        lr=torch.tensor(.0003, device='cuda')
        opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.01,fused=True,capturable=True)
        ids=train_idx[:BATCH].clone()
        def step():
            opt.zero_grad(set_to_none=True)
            batch=[]
            for x,scale in zip(norm,scales,strict=True):
                a=x[ids]
                if args.noise:
                    a=a+torch.randn_like(a)*args.noise/scale
                batch.append(a)
            z=model(*batch)
            loss=F.smooth_l1_loss(z,targets[ids],beta=.08)
            if target_nm is not None:
                worst_squared = (decode(z) - y[ids]).abs().amax(dim=1).square()
                loss = loss + args.joint_weight * (worst_squared / (worst_squared + target_nm**2)).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,foreach=True)
            opt.step()
            return loss

        best_key = None
        log=[]
        graph=torch.cuda.CUDAGraph()
        side=torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for idx in train_idx[:3*BATCH].split(BATCH):
                ids.copy_(idx)
                step()
        torch.cuda.current_stream().wait_stream(side)
        with torch.cuda.graph(graph):
            loss=step()
        print(args.mode,args.seed,fold,"parameters",sum(p.numel() for p in model.parameters()),flush=True)
        for epoch in range(1,args.epochs+1):
            rate=args.lr*min(epoch/8,1)*(.015+.985*.5*(1+math.cos(math.pi*epoch/args.epochs)))
            lr.fill_(rate)
            model.train()
            for idx in train_idx[torch.randperm(len(train_ids),device="cuda")].split(BATCH):
                ids.copy_(idx)
                graph.replay()
            if epoch%10==0 or epoch==args.epochs:
                model.eval()
                with torch.no_grad():
                    pred=decode(model(*(x[valid] for x in norm)))
                    values=stats(pred,y[valid])
                if not math.isfinite(values[0]): raise RuntimeError("Nonfinite validation prediction")
                elapsed=time.perf_counter()-start
                log.append([epoch,rate,loss.item(),*values,elapsed])
                if epoch%50==0 or epoch in (10,args.epochs):
                    print(f"fold {fold} epoch {epoch} val MAE {values[0]:.3f} nm, ±20 {values[3]}/100, {elapsed:.1f}s",flush=True)
                key = (values[0],)
                if target_nm is not None:
                    pass_count = values[1 if target_nm == 5 else 2]
                    key = (-pass_count, values[0])
                if best_key is None or key < best_key:
                    best_key = key
                    torch.save(dict(weights=model.state_dict(),epoch=epoch,settings=vars(args),
                        train_ids=train_idx,val_ids=valid,test_ids=test,centers=centers,scales=scales,
                        channels=chans,val_mae=values[0]),out/"writing.pt")
                    (out/"writing.pt").replace(checkpoint)
                with (out/"history.csv").open("w",newline="") as f:
                    w=csv.writer(f)
                    w.writerow(["epoch","lr","last_batch_loss","val_mae","pass5","pass10","pass20","pass50","elapsed_s"])
                    w.writerows(log)
    state=torch.load(checkpoint,weights_only=True,map_location="cuda")
    for key in ("epochs","noise","width","lr","seed","mode"):
        if state["settings"][key]!=vars(args)[key]: raise ValueError(f"Saved settings differ for {key}")
    for key in ("target_tolerance_nm", "joint_weight"):
        if state["settings"].get(key) != vars(args).get(key):
            raise ValueError(f"Saved settings differ for {key}")
    assert torch.equal(state["test_ids"],test)
    model.load_state_dict(state["weights"])
    model.eval()
    with torch.inference_mode():
        for split,index in [("val",valid),("test",test)]:
            if split=="test" and args.validation_only: continue
            pred=torch.cat([decode(model(*(x[ii] for x in norm))) for ii in index.split(200)])
            print(f"{args.mode}_{args.seed} fold {fold} {split} epoch {state['epoch']}",stats(pred,y[index]),flush=True)
            with (out/f"{split}.csv").open("w",newline="") as f:
                w=csv.writer(f)
                w.writerow(["fold","geometry_id",*NAMES])
                w.writerows((fold,int(i),*r) for i,r in zip(index.cpu().numpy(),pred.cpu().numpy(),strict=True))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--mode",choices=["sparse"],default="sparse")
    ap.add_argument("--folds",nargs="+",type=int,default=list(range(1,6)))
    ap.add_argument("--seed",type=int,default=71)
    ap.add_argument("--epochs",type=int,default=250)
    ap.add_argument("--width",type=int,default=48)
    ap.add_argument("--noise",type=float,default=.006)
    ap.add_argument("--lr",type=float,default=.0018)
    ap.add_argument("--validation-only",action="store_true")
    args=ap.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.allow_tf32=True
    xs,y=load(args.mode)
    for split in fold_ids(len(y)):
        if split[0] in args.folds:
            train(xs,y,*split,args)
            torch.cuda.empty_cache()


if __name__=="__main__":
    main()
