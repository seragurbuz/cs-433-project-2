"""Verify held-out predictions against the saved weights and summarize paired results."""
import numpy as np
import pandas as pd
import torch

from experiments.sparse_cnn.predict import Predictor, SEEDS, combine_estimates
from experiments.sparse_cnn.train import DATA, ROOT, STAGE, NAMES
from experiments.shared.cv_split import fold_ids


def read(path,fold,ids):
    table=pd.read_csv(path)
    np.testing.assert_array_equal(table.geometry_id,ids)
    assert (table.fold==fold).all()
    return table[list(NAMES)].to_numpy(float)


def summarize(fold,name,error):
    top=error.max(1)
    row=dict(fold=fold,model=name,n=len(error),mae_nm=error.mean(),
             p95_worst_nm=np.quantile(top,.95),worst_nm=top.max())
    row.update({key+"_mae_nm":value for key,value in zip(NAMES,error.mean(0),strict=True)})
    for t in (5,10,20,50):
        row[f"within_{t}"]=int((top<=t).sum())
        row[f"percent_{t}"]=100*(top<=t).mean()
    return row


def compare(name,err,base):
    good=err.max(1)<=20
    old=base.max(1)<=20
    diff=np.column_stack((100*(good.astype(float)-old), (base-err).mean(1)))
    rng=np.random.default_rng(433)
    samples=[]
    for _ in range(50):
        ids=rng.integers(0,len(diff),size=(100,len(diff)))
        samples.append(diff[ids].mean(1))
    lo,hi=np.quantile(np.concatenate(samples),[.025,.975],axis=0)
    return dict(model=name,rescued=int((good&~old).sum()),lost=int((old&~good).sum()),
        gain_pp=diff[:,0].mean(),low_pp=lo[0],high_pp=hi[0],mae_reduction_nm=diff[:,1].mean(),
        low_nm=lo[1],high_nm=hi[1])


def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.allow_tf32=True
    original=ROOT/"baseline/results"
    truth=np.load(DATA/"ids.npz")["geometry"].astype(float)
    assert len(np.unique(truth,axis=0))==5000
    te,tm=(np.load(STAGE/f"sparse_{p}.npy").reshape(-1,61,9) for p in ("TE","TM"))
    with np.load(DATA/"arrays.npz") as bundle:
        np.testing.assert_array_equal(truth,bundle["geometry"])
        for p,x in zip(("TE","TM"),(te,tm),strict=True):
            np.testing.assert_array_equal(x,bundle[f"sparse_{p}"].reshape(x.shape))
    rows,records,checks=[],[],[]
    errors={}
    for fold,tr,va,ids in fold_ids(len(truth)):
        np.testing.assert_array_equal(np.sort(np.r_[tr,va,ids]),np.arange(5000))
        pred={"old_cnn":read(original/f"cnn_fold{fold}.csv",fold,ids)}
        # Check saved estimates against a fresh evaluation requiring only paired scan pixels.
        model=Predictor(f"fold{fold}")
        inputs=torch.as_tensor(np.stack([te[ids],tm[ids]],axis=-1).reshape(-1,61,18),device=model.device)
        outputs=torch.cat([model.estimates(b) for b in inputs.split(200)],dim=1).cpu().numpy()
        for s,out in zip(SEEDS,outputs,strict=True):
            name=f"sparse_{s}"
            path=ROOT/name/f"fold{fold}"
            stored=torch.load(path/"best.pt",weights_only=True,map_location="cpu")
            for key,arr in (("train",tr),("val",va),("test",ids)):
                np.testing.assert_array_equal(stored[f"{key}_ids"].numpy(),arr)
            log=pd.read_csv(path/"history.csv")
            assert log.epoch.iloc[-1]==stored["settings"]["epochs"]
            assert log.loc[log.val_mae.idxmin(),"epoch"]==stored["epoch"]
            pred[name]=read(path/"test.csv",fold,ids)
            delta=abs(pred[name]-out).max()
            np.testing.assert_allclose(pred[name],out,rtol=0,atol=.005)
            checks.append(dict(fold=fold,seed=s,epoch=stored["epoch"],val_mae=stored["val_mae"],
                max_reload_error_nm=delta,training_seconds=log.elapsed_s.iloc[-1]))
        pred["cnn_average"]=np.mean([pred[f"sparse_{s}"] for s in SEEDS],axis=0)
        np.testing.assert_allclose(model.predict(te[ids],tm[ids]),pred["cnn_average"],rtol=0,atol=.005)
        pred["local"]=read(ROOT/"local"/f"predictions_fold{fold}.csv",fold,ids)
        pred["average_with_local"]=combine_estimates(pred["cnn_average"],pred["local"])
        pred["limited_local"]=combine_estimates(pred["cnn_average"],pred["local"],True)
        pred["forward_reference"]=read(original/f"forward_fold{fold}.csv",fold,ids)
        data={"fold":fold,"geometry_id":ids}
        for j,d in enumerate(NAMES):
            data["true_"+d]=truth[ids,j]
        for name,estimate in pred.items():
            assert estimate.shape==(1000,3) and np.isfinite(estimate).all()
            err=abs(estimate-truth[ids])
            errors.setdefault(name,[]).append(err)
            rows.append(summarize(fold,name,err))
            for j,d in enumerate(NAMES):
                data[f"{name}_{d}"]=estimate[:,j]
        records.append(pd.DataFrame(data))
    all_cases=pd.concat(records,ignore_index=True)
    np.testing.assert_array_equal(np.sort(all_cases.geometry_id),np.arange(5000))
    effects=[]
    for name,parts in errors.items():
        err=np.concatenate(parts)
        rows.append(summarize("all",name,err))
        if name not in ("old_cnn","forward_reference"):
            effects.append(compare(name,err,np.concatenate(errors["old_cnn"])))
    scores=pd.DataFrame(rows)
    scores.to_csv(ROOT/"summary.csv",index=False)
    pd.DataFrame(effects).to_csv(ROOT/"paired.csv",index=False)
    pd.DataFrame(checks).to_csv(ROOT/"checks.csv",index=False)
    all_cases.to_csv(ROOT/"predictions.csv",index=False)
    print(scores[scores.fold=="all"].round(3).to_string(index=False))


if __name__=="__main__":
    main()
