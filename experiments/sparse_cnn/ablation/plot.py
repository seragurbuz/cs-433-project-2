"""Plot the complete 100-epoch factorial and its order-averaged gains."""
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from experiments.sparse_cnn.ablation.run import HERE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", type=int, metavar="SEED", help="Plot a locally rescored study.")
    seed = parser.parse_args().local
    source = HERE if seed is None else HERE / "runs" / f"seed{seed}" / "results"
    target = HERE / "runs" if seed is None else source
    grid=pd.read_csv(source/"factorial.csv").query("stage == 'selected'")
    effects=pd.read_csv(source/"architecture_effects.csv").query("stage == 'selected'")
    # If the entire factorial is repeated, report the mean across the included training seeds.
    effects=effects.groupby("factor").average_gain_pp.mean().sort_values(ascending=False)
    lookup=grid.groupby(["layout","activation","channels","output"]).pct_20.mean()
    rows=[("old","ReLU"),("old","SiLU"),("revised","ReLU"),("revised","SiLU")]
    cols=[(20,"32"),(20,"128-64"),(64,"32"),(64,"128-64")]
    a=np.array([[lookup.loc[r+c] for c in cols] for r in rows])
    fig=plt.figure(figsize=(12.6,6.05),facecolor="#ffffff")
    fig.text(.04,.913,"Which CNN changes improved grating recovery?",fontsize=21,weight="bold",color="#172d40")
    fig.text(.04,.85,f"5,000 held-out simulations per configuration  ·  100 epochs  ·  Same TE and TM images  ·  {grid.seed.nunique()} training seed"+("s" if grid.seed.nunique()>1 else ""),fontsize=11.5,color="#476175")
    ax=fig.add_axes([.163,.253,.36,.454])
    cmap=LinearSegmentedColormap.from_list("score",["#edf4f6","#a5d9d0","#348c83","#00534f"])
    ax.imshow(a,aspect="auto",cmap=cmap,vmin=34,vmax=94)
    for i in range(4):
        for j in range(4):
            ax.text(j,i,f"{a[i,j]:.1f}%",fontsize=13,weight="bold",ha="center",va="center",
                    color="#ffffff" if a[i,j]>72 else "#17354b")
    ax.set_xticks(range(4),["20\nsmall","20\nlarge","64\nsmall","64\nlarge"],fontsize=10)
    ax.set_yticks(range(4),["Original  /  ReLU","Original  /  SiLU","Revised  /  ReLU","Revised  /  SiLU"],fontsize=10)
    ax.tick_params(length=0,pad=8)
    for i in [.5,1.5,2.5]:
        ax.axhline(i,color="white",lw=2)
        ax.axvline(i,color="white",lw=2)
    ax.spines[:].set_visible(False)
    ax.set_xlabel("Channels and output layer size",fontsize=10,color="#476175",labelpad=6)
    fig.text(.04,.756,"Success rate by network design",fontsize=14,weight="bold",color="#172d40")
    fig.text(.575,.756,"Average contribution to the gain",fontsize=14,weight="bold",color="#172d40")
    ax=fig.add_axes([.575,.229,.38,.505])
    limit=max(effects.max()*1.26,5)
    ax.set(xlim=(min(0,effects.min()-1),limit),ylim=(-.53,3.95))
    for i,(name,value) in enumerate(effects.items()):
        y=3-i
        ax.text(0,y+.31,name,fontsize=11,va="center",color="#17354b")
        ax.barh(y-.08,value,height=.3,color=["#006c67","#1a877d","#42899a","#698aa3"][i])
        ax.text(max(value,0)+limit*.02,y-.08,f"{value:+.1f} pp",va="center",fontsize=11,weight="bold",color="#172d40")
    ax.axis("off")
    fig.text(.575,.137,"Gains average all 24 orders of changing the four factors.",fontsize=10,color="#476175")
    fig.text(.04,.042,"Success requires period, width and height all within ±20 nm.  Small output head = 32 hidden units.  Large = 128 then 64.  pp = percentage points.",fontsize=9.6,color="#476175")
    target.mkdir(parents=True, exist_ok=True)
    fig.savefig(target/"architecture.png",dpi=155)
    plt.close(fig)
    print(f"Saved {target / 'architecture.png'}")


if __name__=="__main__":
    main()
