"""Two-by-two CPU test of activation and schedule on the original archived CNN."""
from .reproduce import HERE, cnn, fold_ids, load_data
from concurrent.futures import ProcessPoolExecutor
import csv
import math
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from experiments.sparse_cnn.baseline import gaussian_resnet as old
from experiments.sparse_cnn.baseline.direct import ResidualBlock

BUILD = old.build_model
ADAM = torch.optim.AdamW
PER_EPOCH = math.ceil(3900/old.BATCH_SIZE)
ARMS = ("silu", "cosine", "both")


class SmoothBlock(nn.Module):
    """Keep original branch parameters, replacing the inner and post-addition ReLUs."""
    def __init__(self, block):
        super().__init__()
        self.branch = block.branch
        self.branch[1] = nn.SiLU()

    def forward(self, x):
        return torch.nn.functional.silu(x+self.branch(x))


def smooth_model(name):
    net=BUILD(name)
    for index, layer in enumerate(net):
        if isinstance(layer,nn.ReLU):
            net[index]=nn.SiLU()
        elif isinstance(layer,ResidualBlock):
            net[index]=SmoothBlock(layer)
    assert sum(isinstance(layer,nn.SiLU) for layer in net.modules())==4
    assert sum(isinstance(layer,SmoothBlock) for layer in net.modules())==2
    return net


def cosine_adam(parameters,lr,weight_decay):
    opt=ADAM(parameters,lr=lr,weight_decay=weight_decay)
    step=0
    def before_update(optimizer,args,kwargs):
        nonlocal step
        if step%PER_EPOCH==0:
            epoch=step//PER_EPOCH+1
            rate=lr*min(epoch/8,1)*(.015+.985*.5*(1+math.cos(math.pi*epoch/old.EPOCHS)))
            for group in optimizer.param_groups:
                group["lr"]=rate
        step+=1
    opt.register_step_pre_hook(before_update)
    return opt


def run(arm,fold):
    # Leave the fitting loop, batch order, noise generator, CPU execution and epoch-100
    # readout identical to experiments.sparse_cnn.baseline.cnn.run_fold. Only these two hooks vary.
    cnn.RESULTS=HERE/arm
    factory=smooth_model if arm in ("silu","both") else BUILD
    optimizer=cosine_adam if arm in ("cosine","both") else ADAM
    print("Start",arm,fold,flush=True)
    with patch.object(old,"build_model",factory), patch.object(torch.optim,"AdamW",optimizer):
        cnn.run_fold(fold)
    geometry,_,_=load_data()
    test=next(item[3] for item in fold_ids(len(geometry)) if item[0]==fold)
    pred=read(arm,fold,test)
    print("Result",arm,fold,score(arm,fold,abs(pred-geometry[test])),flush=True)


def read(arm,fold,test):
    folder=HERE if arm=="original" else HERE/arm
    path=folder/f"cnn_fold{fold}.csv"
    cnn.check_file(path,fold,test)
    return np.loadtxt(path,delimiter=",",skiprows=1,usecols=(2,3,4))


def score(arm,fold,err):
    row=dict(arm=arm,fold=fold,n=len(err),mae_nm=float(err.mean()))
    for dim,mae in zip(("period","width","height"),err.mean(0),strict=True):
        row[dim+"_mae_nm"]=float(mae)
    for tol in (5,10,20,50):
        passed=err.max(1)<=tol
        row[f"within_{tol}"]=int(passed.sum())
        row[f"percent_{tol}"]=float(100*passed.mean())
    return row


def summarize():
    geometry,_,_=load_data()
    rows=[]
    for arm in ("original",*ARMS):
        errors=[]
        for fold,_,_,test in fold_ids(len(geometry)):
            errors.append(abs(read(arm,fold,test)-geometry[test]))
            rows.append(score(arm,fold,errors[-1]))
        rows.append(score(arm,"all",np.vstack(errors)))
        print(rows[-1],flush=True)
    with (HERE/"factorial.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    jobs=[(arm,fold) for fold in range(1,6) for arm in ARMS]
    with ProcessPoolExecutor(max_workers=1) as pool:
        others=[pool.submit(run,*job) for job in jobs[1::2]]
        for job in jobs[::2]:
            run(*job)
        for future in others:
            future.result()
    summarize()
