"""Paired architecture and training ablations on the existing 5 outer folds."""
import argparse
from itertools import product
import json
import math
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from experiments.sparse_cnn.train import Direct, Block, load, encode, decode
from experiments.shared.cv_split import fold_ids

HERE = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Recipe:
    arch: str = "current"
    width: int = 64
    depth: int = 4
    activation: str = "silu"
    epochs: int = 400
    batch: int = 156
    schedule: str = "cosine"
    lr: float = .0018
    wd: float = .01
    clip: bool = True
    beta: float = .08
    noise: str = "current"
    scaling: str = "current"
    head: str = "current"
    gain: float = .35


NEW = Recipe()
OLD = Recipe(arch="old",width=20,depth=2,activation="relu",epochs=100,batch=64,
             schedule="constant",lr=.001,wd=.002,clip=False,beta=.5,noise="old",
             scaling="old",head="old",gain=1.)
ARCH = ("arch","width","depth","activation","head","gain")


def architecture(training,network):
    return replace(training,**{k:getattr(network,k) for k in ARCH})


SHORT=replace(NEW,epochs=100)
RUNS = {
    "full":NEW,
    "short":SHORT,
    "old":OLD,
    "new_arch_old_training":architecture(OLD,NEW),
    "old_arch_new_training":architecture(NEW,OLD),
    "old_arch_short":architecture(SHORT,OLD),
    "short_relu":replace(SHORT,activation="relu"),
    "short_relu_fixed":replace(SHORT,activation="relu",schedule="constant"),
    "short_fixed":replace(SHORT,schedule="constant"),
    "short_fixed_low":replace(SHORT,schedule="constant",lr=.001),
    "short_low":replace(SHORT,lr=.001),
    "short_narrow":replace(SHORT,width=20),
    "short_shallow":replace(SHORT,depth=2),
    "short_old_noise":replace(SHORT,noise="old"),
    "short_no_noise":replace(SHORT,noise="none"),
    "short_beta":replace(SHORT,beta=.5),
    "short_no_clip":replace(SHORT,clip=False),
    "short_decay":replace(SHORT,wd=.002),
    "short_scaling":replace(SHORT,scaling="old"),
    "short_batch":replace(SHORT,batch=64),
    "short_head":replace(SHORT,head="old"),
    "short_gain":replace(SHORT,gain=1.),
    "full_relu":replace(NEW,activation="relu"),
    "full_fixed":replace(NEW,schedule="constant"),
    "full_narrow":replace(NEW,width=20),
    "full_shallow":replace(NEW,depth=2),
    "full_old_noise":replace(NEW,noise="old"),
    "full_beta":replace(NEW,beta=.5),
    "old_silu":replace(OLD,activation="silu"),
    "old_cosine":replace(OLD,schedule="cosine"),
    "old_cosine_silu":replace(OLD,schedule="cosine",activation="silu"),
}

# 2^4 full factorial at 100 epochs. Reuse existing aliases where the runs coincide.
# Bit order is backbone, width, activation, output head.
FACTORIAL={}
for bits in product((0,1),repeat=4):
    base,wide,silu,large=bits
    config=replace(SHORT if base else RUNS["old_arch_short"],
                   width=64 if wide else 20,activation="silu" if silu else "relu",
                   head="current" if large else "old")
    label=next((k for k,r in RUNS.items() if r==config),"factor_"+"".join(map(str,bits)))
    RUNS[label]=config
    FACTORIAL[bits]=label

# Long-schedule check of the original convolutional layout with the other upgrades.
RUNS["full_original_layout"]=replace(RUNS[FACTORIAL[0,1,1,1]],epochs=400)

# Exactly the 33 configurations in the published tables. RUNS also contains
# exploratory variants that were never part of the reported comparison.
STUDY = tuple(name for name in RUNS if name in {
    *FACTORIAL.values(), "old", "new_arch_old_training", "full", "old_arch_new_training",
    "full_original_layout", "short_fixed", "short_fixed_low", "short_low", "short_shallow",
    "short_beta", "short_old_noise", "short_no_noise", "short_gain", "short_no_clip",
    "short_scaling", "short_decay", "short_batch",
})


class OriginalBlock(nn.Module):
    def __init__(self,c,act):
        super().__init__()
        self.branch=nn.Sequential(nn.Conv2d(c,c,(1,3),padding=(0,1)),act(),
                                  nn.Conv2d(c,c,(1,3),padding=(0,1)))
        self.out=act()

    def forward(self,x):
        return self.out(x+self.branch(x))


class Original(nn.Module):
    """Original topology using 1 x k kernels on the same interleaved 18 traces."""
    def __init__(self,c,act,head):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(18,c,(1,5),padding=(0,2)),act(),
            OriginalBlock(c,act),OriginalBlock(c,act),nn.AdaptiveAvgPool2d((1,8)),
            nn.Flatten(),nn.Linear(8*c,32),act(),nn.Linear(32,3))
        if head=="current":
            self.net[6]=nn.Linear(8*c,128)
            self.net[8]=nn.Linear(128,64)
            self.net.append(act())
            self.net.append(nn.Linear(64,3))

    def forward(self,x):
        return self.net(x.transpose(1,2).unsqueeze(2).contiguous(memory_format=torch.channels_last))


class Unscaled(Block):
    def forward(self,x):
        return x+self.fn(x)


def network(r):
    act=nn.SiLU if r.activation=="silu" else nn.ReLU
    if r.arch=="old":
        return Original(r.width,act,r.head)
    model=Direct([18],r.width)
    if r.depth==2:
        # Preserve the other layers' initialization, including the output head.
        model.encoders[0].net[3]=nn.Identity()
        model.encoders[0].net[6]=nn.Identity()
    if r.head=="old":
        model.head=nn.Sequential(nn.Linear(6*r.width,32),act(),nn.Linear(32,3))
    for m in list(model.modules()):
        if isinstance(m,Block) and r.gain==1:
            m.__class__=Unscaled
        if r.activation=="relu":
            for name,child in m.named_children():
                if isinstance(child,nn.SiLU): setattr(m,name,nn.ReLU())
    return model


def train(x,y,split,name,seed):
    fold,tr,va,te=split
    r=RUNS[name]
    dest=HERE/"runs"/f"seed{seed}"/name/f"fold{fold}.npz"
    if dest.exists():
        with np.load(dest) as a:
            assert json.loads(str(a["recipe"]))==asdict(r)
            np.testing.assert_array_equal(te,a["test"])
        return
    dest.parent.mkdir(parents=True,exist_ok=True)
    t0=time.perf_counter()
    torch.manual_seed(seed)
    train_ids,val_ids,test_ids=[torch.as_tensor(k,device="cuda") for k in (tr,va,te)]
    center=x[train_ids].mean(0)
    if r.scaling=="old":
        scale=x[train_ids].std(0,correction=0).clamp_min(1.e-8)
        coords=torch.stack((y[:,0],y[:,1]/y[:,0],y[:,2]),dim=1)
        mu=coords[train_ids].mean(0)
        sd=coords[train_ids].std(0,correction=0)
        target=(coords-mu)/sd
        def physical(z):
            p,f,h=(z*sd+mu).T
            p=p.clamp(200,1000)
            return torch.stack((p,torch.minimum((p*f.clamp(.2,.8)).clamp_min(60),p-60),h.clamp(100,1200)),1)
    else:
        scale=x[train_ids].std(0).clamp_min(.025)
        target=encode(y)
        physical=decode
    norm=(x-center)/scale
    model=network(r).to("cuda",memory_format=torch.channels_last)
    lr=torch.tensor(.0003 if r.schedule=="cosine" else r.lr,device="cuda")
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=r.wd,fused=True,capturable=True)
    idx=train_ids[:r.batch].clone()
    mask=torch.zeros((r.batch,1,1),device="cuda",dtype=torch.bool)
    mask_rng=torch.Generator(device="cuda").manual_seed(4331220)

    def step(ids,chosen):
        opt.zero_grad(set_to_none=True)
        a=norm[ids]
        noise=torch.randn_like(a)
        if r.noise=="current":
            a=a+noise*.004/scale
        elif r.noise=="old":
            a=torch.where(chosen,((x[ids]+noise*.01).clamp(0,1)-center)/scale,a)
        else:
            # Advance the RNG just as in the noisy run.
            a=a+noise*0.
        loss=F.smooth_l1_loss(model(a),target[ids],beta=r.beta)
        loss.backward()
        if r.clip:
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,foreach=True)
        opt.step()

    graph=torch.cuda.CUDAGraph()
    side=torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for ids in train_ids[:3*r.batch].split(r.batch):
            idx.copy_(ids)
            if r.noise=="old": mask[:r.batch//2]=True
            step(idx,mask)
    torch.cuda.current_stream().wait_stream(side)
    with torch.cuda.graph(graph):
        step(idx,mask)
    history=[]
    best=float("inf")
    for epoch in range(1,r.epochs+1):
        if r.schedule=="cosine":
            lr.fill_(r.lr*min(epoch/8,1)*(.015+.985*.5*(1+math.cos(math.pi*epoch/r.epochs))))
        order=train_ids[torch.randperm(len(tr),device="cuda")]
        if r.noise=="old":
            chosen=(torch.randperm(len(tr),device="cuda",generator=mask_rng)<len(tr)//2).view(-1,1,1)
        for j,ids in enumerate(order.split(r.batch)):
            if r.noise=="old":
                mask[:len(ids)].copy_(chosen[j*r.batch:j*r.batch+len(ids)])
            if len(ids)==r.batch:
                idx.copy_(ids)
                graph.replay()
            else:
                step(ids,mask[:len(ids)])
        if epoch%10==0:
            with torch.no_grad():
                err=abs(physical(model(norm[val_ids]))-y[val_ids])
                score=err.mean().item()
                if not math.isfinite(score): raise ValueError((name,seed,fold,epoch))
                history.append([epoch,score,(err.amax(1)<=20).sum().item(),lr.item()])
                if score<best:
                    best=score
                    best_epoch=epoch
                    weights={k:v.detach().clone() for k,v in model.state_dict().items()}
    model.eval()
    with torch.no_grad():
        def predict():
            return torch.cat([physical(model(norm[i])) for i in test_ids.split(200)]).cpu().numpy()
        final=predict()
        model.load_state_dict(weights)
        selected=predict()
    updates=int(next(iter(opt.state.values()))["step"].item())
    assert updates==3+math.ceil(len(tr)/r.batch)*r.epochs
    assert np.isfinite(selected).all() and np.isfinite(final).all()
    duration=time.perf_counter()-t0
    tmp=dest.with_suffix(".tmp.npz")
    np.savez(tmp,recipe=json.dumps(asdict(r)),seed=seed,fold=fold,train=tr,val=va,test=te,
             truth=y[test_ids].cpu().numpy(),selected=selected,final=final,best_epoch=best_epoch,
             history=np.asarray(history),seconds=duration,updates=updates,
             parameters=sum(p.numel() for p in model.parameters()))
    tmp.replace(dest)
    passes=[int((abs(z-y[test_ids].cpu().numpy()).max(1)<=20).sum()) for z in (selected,final)]
    print(f"{name} seed={seed} fold={fold} selected/final={passes}, epoch={best_epoch}, {duration:.1f}s",flush=True)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--runs",nargs="+",choices=[*RUNS,"factorial","study"],required=True)
    ap.add_argument("--seeds",nargs="+",type=int,default=[72])
    ap.add_argument("--folds",nargs="+",type=int,default=[1,2,3,4,5])
    args=ap.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.allow_tf32=True
    (x,),y=load("sparse")
    for seed in args.seeds:
        groups = {"factorial": FACTORIAL.values(), "study": STUDY}
        jobs = [name for group in args.runs for name in groups.get(group, [group])]
        for name in dict.fromkeys(jobs):
            for split in fold_ids(len(y)):
                if split[0] in args.folds:
                    train(x,y,split,name,seed)


if __name__=="__main__":
    main()
