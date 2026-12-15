"""Check every held-out ID and summarize controlled contrasts, all on the same simulations."""
import argparse
import json
import math
from dataclasses import asdict
import numpy as np
import pandas as pd

from .archive import ARCHIVE, pack, records
from .run import HERE, RUNS, STUDY
from . import factors
from experiments.sparse_cnn.train import DATA
from experiments.shared.cv_split import fold_ids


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


def tables(arrays):
    seed = int(arrays['seed'])
    geometry=np.load(DATA/"ids.npz")["geometry"]
    folds=list(fold_ids(len(geometry)))
    ids=np.concatenate([s[3] for s in folds])
    np.testing.assert_array_equal(np.sort(ids),np.arange(5000))
    truth=geometry[ids].astype(float)
    table=pd.read_csv(HERE.parent/"predictions.csv")
    np.testing.assert_array_equal(table.geometry_id,ids)
    rows,details,comparisons,errors=[],[],[],{}
    def store(name,pred):
        if pred.shape != (5000, 3) or not np.isfinite(pred).all():
            raise ValueError(f"Invalid predictions for {name}")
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
        x=pd.concat([pd.read_csv(p) for p in paths],ignore_index=True)
        np.testing.assert_array_equal(x.geometry_id,ids)
        np.testing.assert_array_equal(x.fold,np.repeat(np.arange(1,6),1000))
        store("cpu/"+name,x[["period","width","height"]].to_numpy(float))
    audit=[]
    for name, results in records(arrays):
        recipe = RUNS[name]
        values = {"selected": [], "final": []}
        for (fold, tr, va, te), z in zip(folds, results, strict=True):
            if int(z["fold"]) != fold or json.loads(str(z["recipe"])) != asdict(recipe):
                raise ValueError(f"Incorrect recipe or fold for {name}, fold {fold}")
            for key, expected in (("train", tr), ("val", va), ("test", te), ("truth", geometry[te])):
                np.testing.assert_array_equal(z[key], expected)
            np.testing.assert_equal(int(z["updates"]), 3 + recipe.epochs * math.ceil(3900 / recipe.batch))
            history = z["history"]
            np.testing.assert_equal(int(history[history[:, 1].argmin(), 0]), int(z["best_epoch"]))
            np.testing.assert_array_equal(history[:, 0], np.arange(10, recipe.epochs + 1, 10))
            for key in values:
                values[key].append(z[key].astype(float))
            item = dict(seed=seed, run=name, fold=fold, epoch=int(z["best_epoch"]),
                        parameters=int(z["parameters"]), updates=int(z["updates"]),
                        seconds=float(z["seconds"]), **asdict(recipe))
            if name == "full" and seed == 72:
                saved = table[table.fold == fold]
                np.testing.assert_array_equal(saved.geometry_id, te)
                archived = saved[["sparse_72_period", "sparse_72_width", "sparse_72_height"]].to_numpy()
                item["max_diff_archived_nm"] = abs(archived - z["selected"]).max()
            audit.append(item)
        for key, parts in values.items():
            store(f"seed{seed}/{name}/{key}", np.concatenate(parts))
    def compare(label,a,b):
        if a in errors and b in errors:
            comparisons.append(dict(contrast=label,A=a,B=b,**paired(errors[a],errors[b])))
    compare("archived single vs old","archive/sparse_72","archive/old_cnn")
    compare("averaging vs best single","archive/cnn_average","archive/sparse_72")
    for a,b in (("silu","baseline"),("cosine","baseline"),("both","baseline"),
                ("both","silu"),("both","cosine")):
        compare(f"CPU {a} vs {b}","cpu/"+a,"cpu/"+b)
    def key(name,stage="selected"):return f"seed{seed}/{name}/{stage}"
    for stage in ("selected","final"):
        for a,b in [
            ("full","short"),("full","old"),("full","old_arch_new_training"),
            ("new_arch_old_training","old"),("old_arch_new_training","old"),
            ("full","new_arch_old_training"),("short","old_arch_short"),
            ("short","new_arch_old_training"),("old_arch_short","old"),
            ("short_low","short_fixed_low"),("short_relu","short_relu_fixed"),
            ("short_fixed","short_relu_fixed"),("short_fixed","short_fixed_low")]:
            compare(f"{a} vs {b}",key(a,stage),key(b,stage))
        for name in STUDY:
            if name.startswith(("short_","full_")):
                base=name.split("_")[0]
                compare(f"{base} vs {name}",key(base,stage),key(name,stage))
    for name in STUDY:
        compare(f"{name} selection vs final",key(name),key(name,"final"))

    return {"audit": pd.DataFrame(audit), "scores": pd.DataFrame(rows),
            "folds": pd.DataFrame(details), "effects": pd.DataFrame(comparisons)}


def verify():
    """Check the packaged experiment against every published score without writing files."""
    with np.load(ARCHIVE, allow_pickle=False) as archive:
        results = tables(archive)
    results.update(factors.tables(results["folds"]))
    for name, actual in results.items():
        expected = pd.read_csv(HERE / f"{name}.csv")
        pd.testing.assert_frame_equal(actual, expected, check_exact=False, rtol=1e-9, atol=1e-9)
    np.testing.assert_equal(json.loads((HERE / "factor_codes.json").read_text()), factors.codes())
    print(f"Verified {len(STUDY)} CNN configurations, {len(results['audit'])} folds "
          f"and {len(results['scores'])} score rows.")


def score_local(seed):
    """Keep regenerated tables independent of the reference files and other seeds."""
    arrays = pack(HERE / "runs" / f"seed{seed}", seed)
    results = tables(arrays)
    results.update(factors.tables(results["folds"]))
    output = HERE / "runs" / f"seed{seed}" / "results"
    output.mkdir(parents=True, exist_ok=True)
    for name, frame in results.items():
        frame.to_csv(output / f"{name}.csv", index=False)
    np.savez_compressed(output / ARCHIVE.name, **arrays)
    print(f"Wrote the complete study to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", type=int, metavar="SEED",
                        help="Score all 33 locally trained configurations for a seed.")
    args = parser.parse_args()
    if args.local is None:
        verify()
    else:
        score_local(args.local)
