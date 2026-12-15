"""Paired fold-aware contrasts for the original CNN's activation and schedule experiment."""
from .factorial import HERE, ARMS, read, load_data, fold_ids
import csv
import numpy as np


CONTRASTS={
    "SiLU at constant LR": [-1,1,0,0],
    "SiLU at scheduled LR": [0,0,-1,1],
    "schedule with ReLU": [-1,0,1,0],
    "schedule with SiLU": [0,-1,0,1],
    "both vs original": [-1,0,0,1],
    "interaction": [1,-1,-1,1],
}


def main():
    truth,_,_=load_data()
    errors=[]
    for fold,_,_,test in fold_ids(len(truth)):
        errors.append(np.stack([np.abs(read(arm,fold,test)-truth[test]) for arm in ("original",*ARMS)]))
    e=np.stack(errors)
    assert e.shape==(5,4,1000,3)
    values=np.stack([100.*(e.max(-1)<=20), -e.mean(-1)],axis=-1)
    # Positive numbers favor the changed condition. Stratify the grating bootstrap by fold.
    rows=[]
    for name,weights in CONTRASTS.items():
        d=np.einsum("a,fank->fnk",weights,values)
        means=d.mean(axis=1)
        rng=np.random.default_rng(433)
        boot=[]
        for _ in range(50):
            ids=rng.integers(1000,size=(100,5,1000))
            boot.append(d[np.arange(5)[None,:,None],ids].mean(axis=(1,2)))
        lower,upper=np.quantile(np.vstack(boot),[.025,.975],axis=0)
        row={"comparison":name}
        for i,label in enumerate(("gain_20_pp","mae_reduction_nm")):
            row[label]=means[:,i].mean()
            row[label+"_lo"]=lower[i]
            row[label+"_hi"]=upper[i]
            row[label+"_min_fold"]=means[:,i].min()
            row[label+"_max_fold"]=means[:,i].max()
        rows.append(row)
    with (HERE/"contrasts.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    main()
