"""Check every held-out ID and summarize controlled contrasts, all on the same simulations."""
import json
import math
from dataclasses import asdict
import numpy as np
import pandas as pd

from direct_image.ablation.run import HERE, RUNS
from direct_image.train import DATA
from expanded_study.cv_split import fold_ids


def metrics(err):
    worst = err.max(1)
    row = dict(n=len(worst),mae_nm=err.mean(),period_nm=err[:,0].mean(),
               width_nm=err[:,1].mean(),height_nm=err[:,2].mean())
    for t in (5,10,20):
        row[f"within_{t}"]=int((worst<=t).sum())
        row[f"pct_{t}"]=100*(worst<=t).mean()
    return row


def paired(a,b):
    """A minus B in pass rate. Positive numbers favor A for both accuracy and MAE."""
    a_good=a.max(1)<=20
    b_good=b.max(1)<=20
    win=a_good&~b_good
    loss=~a_good&b_good
    gain=100*(win.astype(float)-loss)
    fold_gain=gain.reshape(5,1000).mean(1)
    # Geometry-level paired standard error conditional on the fitted models.
    se=gain.std(ddof=1)/math.sqrt(len(gain))
    return dict(gain_pp=gain.mean(),wins=win.sum(),losses=loss.sum(),
                mae_reduction_nm=b.mean()-a.mean(),fold_min_pp=fold_gain.min(),
                fold_max_pp=fold_gain.max(),positive_folds=int((fold_gain>0).sum()),
                conditional_se_pp=se)


def main():
    geometry=np.load(DATA/"ids.npz")["geometry"]
    folds=list(fold_ids(len(geometry)))
    ids=np.concatenate([s[3] for s in folds])
    np.testing.assert_array_equal(np.sort(ids),np.arange(5000))
    truth=geometry[ids].astype(float)
    table=pd.read_csv(HERE.parent/"predictions.csv")
    np.testing.assert_array_equal(table.geometry_id,ids)
    rows,details,comparisons,errors=[],[],[],{}
    def store(name,pred):
        assert pred.shape==(5000,3) and np.isfinite(pred).all()
        e=np.abs(truth-pred)
        errors[name]=e
        rows.append(dict(name=name,**metrics(e)))
        for i,part in enumerate(np.split(e,5),1):
            details.append(dict(name=name,fold=i,**metrics(part)))
    for name in ("old_cnn","sparse_72","cnn_average"):
        store("archive/"+name,table[[f"{name}_{k}" for k in ("period","width","height")]].to_numpy(float))
    for name in ("baseline","silu","cosine","both"):
        folder=HERE/"original_check"
        if name!="baseline": folder=folder/name
        paths=[folder/f"cnn_fold{i}.csv" for i in range(1,6)]
        if not all(p.exists() for p in paths): continue
        x=pd.concat([pd.read_csv(p) for p in paths],ignore_index=True)
        np.testing.assert_array_equal(x.geometry_id,ids)
        np.testing.assert_array_equal(x.fold,np.repeat(np.arange(1,6),1000))
        store("cpu/"+name,x[["period","width","height"]].to_numpy(float))
    audit=[]
    for root in sorted((HERE/"runs").glob("seed*")):
        seed=int(root.name[4:])
        for name,r in RUNS.items():
            folder=root/name
            if not all((folder/f"fold{f}.npz").exists() for f in range(1,6)):continue
            keys=("selected","final")
            values={k:[] for k in keys}
            for fold,tr,va,te in folds:
                with np.load(folder/f"fold{fold}.npz") as z:
                    assert int(z["fold"])==fold and int(z["seed"])==seed
                    assert json.loads(str(z["recipe"]))==asdict(r)
                    for key,expected in (("train",tr),("val",va),("test",te),("truth",geometry[te])):
                        np.testing.assert_array_equal(z[key],expected)
                    assert int(z["updates"])==3+r.epochs*math.ceil(3900/r.batch)
                    history=z["history"]
                    assert int(history[history[:,1].argmin(),0])==int(z["best_epoch"])
                    np.testing.assert_array_equal(history[:,0],np.arange(10,r.epochs+1,10))
                    for key in keys: values[key].append(z[key].astype(float))
                    item=dict(seed=seed,run=name,fold=fold,epoch=int(z["best_epoch"]),
                              parameters=int(z["parameters"]),updates=int(z["updates"]),
                              seconds=float(z["seconds"]),**asdict(r))
                    if name=="full" and seed==72:
                        saved=pd.read_csv(HERE.parent/"sparse_72"/f"fold{fold}/test.csv")
                        np.testing.assert_array_equal(saved.geometry_id,te)
                        archived=saved[["period","width","height"]].to_numpy()
                        item["max_diff_archived_nm"]=abs(archived-z["selected"]).max()
                    audit.append(item)
            for key in keys:store(f"{root.name}/{name}/{key}",np.concatenate(values[key]))
    def compare(label,a,b):
        if a in errors and b in errors:
            comparisons.append(dict(contrast=label,A=a,B=b,**paired(errors[a],errors[b])))
    compare("archived single vs old","archive/sparse_72","archive/old_cnn")
    compare("averaging vs best single","archive/cnn_average","archive/sparse_72")
    for a,b in (("silu","baseline"),("cosine","baseline"),("both","baseline"),
                ("both","silu"),("both","cosine")):
        compare(f"CPU {a} vs {b}","cpu/"+a,"cpu/"+b)
    for root in sorted((HERE/"runs").glob("seed*")):
        def key(name,stage="selected"):return f"{root.name}/{name}/{stage}"
        for stage in ("selected","final"):
            for a,b in [
                ("full","short"),("full","old"),("full","old_arch_new_training"),
                ("new_arch_old_training","old"),("old_arch_new_training","old"),
                ("full","new_arch_old_training"),("short","old_arch_short"),
                ("short","new_arch_old_training"),("old_arch_short","old"),
                ("short_low","short_fixed_low"),("short_relu","short_relu_fixed"),
                ("short_fixed","short_relu_fixed"),("short_fixed","short_fixed_low")]:
                compare(f"{a} vs {b}",key(a,stage),key(b,stage))
            for name in RUNS:
                if name.startswith(("short_","full_")):
                    base=name.split("_")[0]
                    compare(f"{base} vs {name}",key(base,stage),key(name,stage))
        for name in RUNS:
            compare(f"{name} selection vs final",key(name),key(name,"final"))
    pd.DataFrame(audit).to_csv(HERE/"audit.csv",index=False)
    pd.DataFrame(rows).to_csv(HERE/"scores.csv",index=False)
    pd.DataFrame(details).to_csv(HERE/"folds.csv",index=False)
    pd.DataFrame(comparisons).to_csv(HERE/"effects.csv",index=False)
    print(pd.DataFrame(rows).query("~name.str.endswith('/final')",engine="python")
          [["name","mae_nm","pct_5","pct_10","pct_20"]].round(3).to_string(index=False))


if __name__=="__main__":
    main()
