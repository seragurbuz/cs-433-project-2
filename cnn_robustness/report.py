"""Validate predictions, aggregate the five folds and plot the paired comparisons."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from expanded_study.cv_split import fold_ids
from .train_grid import ROOT, RUNS, GRIDS

OUT = ROOT / "results"
METHODS = ["default", "ensemble", "none", "gauss2", "fresnel", "mixed"]
SMALL = ["wl31", "ang5", "wl21", "ang3", "both"]


def summarize():
    methods = METHODS+SMALL
    summary = pd.concat([pd.read_csv(OUT/f"{m}.csv") for m in methods],ignore_index=True)
    ids = np.load(ROOT.parent / "expanded_study/data/ids.npz")["geometry"]
    assert len(np.unique(ids,axis=0)) == 5000
    folds = list(fold_ids(5000))
    np.testing.assert_array_equal(np.sort(np.concatenate([te for _,_,_,te in folds])),np.arange(5000))
    paired, checks, records = [], [], []
    success = {}
    for m in methods:
        with np.load(OUT/f"{m}.npz") as f:
            for key in f.files:
                error = abs(f[key] - ids[None])
                good = (error.max(2) <= 20).mean(0)
                success[m,key] = good
                row = summary[(summary.model==m)&(summary.case==key)].iloc[0]
                assert np.isclose(good.mean()*100,row.pass20) and np.isclose(error.mean(),row.mae)
                for fold,tr,va,te in folds:
                    records.append(dict(model=m,case=key,fold=fold,pass20=100*good[te].mean(),
                                        mae=error[:,te].mean()))
        if m in METHODS[:2]:
            continue
        for fold,tr,va,te in folds:
            path = RUNS/m/"sparse_71"/f"fold{fold}"
            history = pd.read_csv(path/"history.csv")
            assert np.array_equal(history.epoch,np.arange(10,251,10))
            val = pd.read_csv(path/"val.csv")
            np.testing.assert_array_equal(val.geometry_id,va)
            vmae = abs(val[["period","width","height"]].values-ids[va]).mean()
            assert abs(vmae-history.val_mae.min()) < .001
            checks.append(dict(model=m,fold=fold,val_mae=vmae,epoch=history.loc[history.val_mae.idxmin(),"epoch"],
                               duration=history.elapsed_s.iloc[-1]))
    for (m,k), a in success.items():
        if m == "default" and k == "clean":
            continue
        ref = ("default", "clean" if m=="default" else k)
        delta = 100*(a-success[ref])
        se = delta.std(ddof=1)/np.sqrt(len(delta))
        paired.append(dict(model=m,case=k,reference=ref[0],reference_case=ref[1],delta_pp=delta.mean(),
                        lo95=delta.mean()-1.96*se,hi95=delta.mean()+1.96*se))
    for a,b in [("ang5","wl31"),("ang3","wl21"),("mixed","fresnel")]:
        for k in ["clean","gauss2","face2_gauss1_corrected"]:
            delta = 100*(success[a,k]-success[b,k])
            se = delta.std(ddof=1)/np.sqrt(len(delta))
            paired.append(dict(model=a,case=k,reference=b,reference_case=k,delta_pp=delta.mean(),
                        lo95=delta.mean()-1.96*se,hi95=delta.mean()+1.96*se))
    pd.DataFrame(checks).to_csv(OUT/"validation.csv",index=False)
    pd.DataFrame(paired).to_csv(OUT/"paired.csv",index=False)
    pd.DataFrame(records).to_csv(OUT/"folds.csv",index=False)
    summary.to_csv(OUT/"summary.csv",index=False)
    return summary


def plot(summary):
    t = summary.pivot(index="case",columns="model",values="pass20")
    frozen = pd.read_csv(ROOT/"interpolation/summary.csv").query("fold=='all' and model=='sparse_71'").set_index("grid")
    data = []
    for m in ["default",*SMALL]:
        name = "full" if m=="default" else m
        sw, sa = GRIDS[name]
        w, a = 60//sw+1, 8//sa+1
        data.append(dict(model=m,grid=f"{w} × {a}",readings=2*w*a,frozen=frozen.loc[name,"percent_20"],
                         retrained=t.loc["clean",m],gauss2=t.loc["gauss2",m]))
    grids = pd.DataFrame(data)
    grids.to_csv(OUT/"resolution.csv",index=False)
    print(grids.round(2).to_string(index=False))
    print(t[METHODS].round(2).to_string())
    fig = plt.figure(figsize=(13.5,7.3))
    left,right = fig.subplots(1,2,gridspec_kw={"width_ratios":[.98,1.18],"wspace":.50})
    fig.subplots_adjust(left=.085,right=.975,top=.76,bottom=.15)
    fig.text(.045,.921,"Recovering all three grating dimensions within ±20 nm",size=20,weight="bold",color="#142f4c")
    fig.text(.045,.869,"5,000 held-out simulated gratings    /    TE and TM together    /    Higher percentages are better",size=12,color="#49637a")
    y = np.arange(len(grids))
    left.set_title("Fewer wavelengths × angles",loc="left",pad=17,weight="bold",size=13)
    for i,row in grids.iterrows():
        left.plot([row.frozen,row.retrained],[i,i],color="#c9d5df",lw=3,zorder=1)
        left.text(row.retrained+1.2,i,f"{row.retrained:.1f}",va="center",color="#005c60",size=10)
        if i:
            left.text(row.frozen-1.4,i,f"{row.frozen:.1f}",va="center",ha="right",color="#556a87",size=10)
    left.scatter(grids.frozen,y,label="Interpolate to original grid",s=44,color="#7892ad",zorder=2)
    left.scatter(grids.retrained,y,label="Train on measured points",s=51,color="#00847e",zorder=3)
    left.set(yticks=y,yticklabels=grids.grid,xlim=(28,102),ylim=(5.5,-.5),xticks=[30,50,70,90])
    left.xaxis.grid(color="#e2e9ef")
    left.set_axisbelow(True)
    left.spines[:].set_visible(False)
    left.tick_params(length=0,pad=7)
    left.legend(frameon=False,loc="upper center",bbox_to_anchor=(.5,-.075),ncol=2,fontsize=9,handletextpad=.3,columnspacing=.8)
    cases = ["clean","gauss2","gauss5","shot625","gain5","offset2","face1","face2","face2_gauss1","face2_gauss1_corrected"]
    models = ["default","gauss2","fresnel","mixed"]
    labels = ["Clean","Gaussian, 2 pp","Gaussian, 5 pp","Photon noise","Trace gain, 5%","Trace offset, 2 pp",
              "One interface","Two interfaces","Two + noise¹","Calibrated¹"]
    values = t.loc[cases,models].values
    right.set_title("Training with different artifacts",loc="left",pad=17,weight="bold",size=13)
    right.imshow(values,aspect="auto",cmap="Blues",vmin=0,vmax=106)
    for (i,j), val in np.ndenumerate(values):
        right.text(j,i,f"{val:.1f}",ha="center",va="center",size=11,color="white" if val>62 else "#142f4c")
    right.set(xticks=np.arange(4),xticklabels=["Default","2 pp noise","Fresnel","Mixed"],yticks=np.arange(len(labels)),yticklabels=labels)
    right.tick_params(length=0,pad=7)
    right.spines[:].set_visible(False)
    fig.text(.565,.046,"¹ Two interfaces with 1 pp Gaussian noise, before and after calibration.",size=9,color="#405e71")
    fig.savefig(OUT/"comparison.png",dpi=145)


if __name__=="__main__":
    plot(summarize())
