"""Exact, order-averaged architecture decomposition for the observed 16 networks."""
from itertools import permutations
import json
import numpy as np
import pandas as pd
from experiments.sparse_cnn.ablation.run import FACTORIAL, HERE


LABELS=("Residual and pooling layout","20 to 64 channels","ReLU to SiLU","Larger output layers")


def analyze(frame,seed,stage):
    data=frame.set_index(["name","fold"])
    folds=range(1,6)
    d={}
    for bits,name in FACTORIAL.items():
        key=f"seed{seed}/{name}/{stage}"
        if (key,1) not in data.index:return [],[]
        d[bits]=np.array([data.loc[(key,i),["pct_20","pct_5","mae_nm"]].to_numpy(float) for i in folds])
    diff={i:[] for i in range(4)}
    for ordering in permutations(range(4)):
        now=[0,0,0,0]
        for i in ordering:
            before=tuple(now)
            now[i]=1
            diff[i].append(d[tuple(now)]-d[before])
    a=(0,0,0,0)
    b=(1,1,1,1)
    avg=np.stack([np.mean(v,axis=0) for v in diff.values()])
    np.testing.assert_allclose(avg.sum(0),d[b]-d[a],atol=1e-8)
    out=[]
    for i,label in enumerate(LABELS):
        alone=tuple(int(j==i) for j in range(4))
        off=tuple(int(j!=i) for j in range(4))
        v=avg[i]
        out.append(dict(seed=seed,stage=stage,factor=label,average_gain_pp=v[:,0].mean(),
                        first_change_pp=(d[alone]-d[a])[:,0].mean(),
                        last_change_pp=(d[b]-d[off])[:,0].mean(),
                        lowest_fold_pp=v[:,0].min(),highest_fold_pp=v[:,0].max(),
                        average_5nm_gain_pp=v[:,1].mean(),mae_reduction_nm=-v[:,2].mean()))
    cells=[]
    for bits,name in FACTORIAL.items():
        means=d[bits].mean(0)
        cells.append(dict(seed=seed,stage=stage,name=name,layout=["old","revised"][bits[0]],
                        channels=[20,64][bits[1]],activation=["ReLU","SiLU"][bits[2]],
                        output=["32","128-64"][bits[3]],pct_20=means[0],pct_5=means[1],mae_nm=means[2]))
    return out,cells


def codes():
    return {"".join(map(str, bits)): name for bits, name in FACTORIAL.items()}


def tables(frame):
    seeds = frame["name"].str.extract(r"^seed(\d+)/", expand=False).dropna().astype(int)
    if seeds.empty:
        raise ValueError("No ablation models found in the fold table")
    contributions, rows = [], []
    for seed in sorted(seeds.unique()):
        for stage in ("selected", "final"):
            effects, grid = analyze(frame, int(seed), stage)
            if not effects:
                raise ValueError(f"Incomplete architecture study for seed {seed}, {stage}")
            contributions.extend(effects)
            rows.extend(grid)
    return {"architecture_effects": pd.DataFrame(contributions), "factorial": pd.DataFrame(rows)}


if __name__ == "__main__":
    results = tables(pd.read_csv(HERE / "folds.csv"))
    for name, frame in results.items():
        pd.testing.assert_frame_equal(frame, pd.read_csv(HERE / f"{name}.csv"),
                                      check_exact=False, rtol=1e-9, atol=1e-9)
    np.testing.assert_equal(json.loads((HERE / "factor_codes.json").read_text()), codes())
    print(results["architecture_effects"].round(3).to_string(index=False))
