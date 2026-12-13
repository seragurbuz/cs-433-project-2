"""What the added transmission errors look like on the saved example."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .optics import angles, throughput
from .train_grid import ROOT


def main():
    with np.load(ROOT.parent/"direct_image/example.npz") as data:
        x = np.stack([data[p] for p in ("TE","TM")],axis=2)
    frac = 1-throughput(1.5,2,angles("cpu")).numpy().reshape(9,2)
    rng = np.random.default_rng(71)
    def rms(z):
        return np.sqrt(np.mean(z*z))
    loss = -.25*frac[None]*x
    def match(z):
        return z*(rms(loss)/rms(z))
    inputs = [x,match(rng.normal(size=x.shape)),match(rng.normal(size=(1,9,2)))*np.ones_like(x),loss]
    fig,ax = plt.subplots(2,4,figsize=(13.2,5.9),sharex=True,sharey=True)
    fig.subplots_adjust(left=.067,right=.977,bottom=.245,top=.725,wspace=.10,hspace=.15)
    fig.text(.065,.909,"Equal amounts of error can look very different",size=19,weight="bold",color="#152b46")
    fig.text(.065,.84,f"Example grating 2010    /    Each added error has {rms(loss)*100:.2f} percentage points RMS across TE and TM.",
             size=11,color="#4c6277")
    for j, title in enumerate(["Original transmission","Independent noise","Trace offsets","Partial Fresnel loss"]):
        ax[0,j].set_title(title,size=11,pad=10,weight="bold")
        for i, pol in enumerate(["TE","TM"]):
            a = ax[i,j]
            im = a.imshow(inputs[j][:,:,i].T*100,aspect="auto",origin="lower",extent=[490,1710,-5,85],
                     cmap="RdBu_r" if j else "viridis", vmin=-8 if j else 0,vmax=8 if j else 100,
                     interpolation="nearest")
            a.set_xticks([500,900,1300,1700])
            a.set_yticks([0,20,40,60,80])
            a.tick_params(labelsize=9)
            if j==0:
                a.set_ylabel(f"{pol} angle (°)",weight="bold")
                raw = im
            if i==1:
                a.set_xlabel("Wavelength (nm)")
    fig.colorbar(raw,cax=fig.add_axes([.07,.102,.20,.025]),orientation="horizontal",label="Transmission (%)")
    fig.colorbar(im,cax=fig.add_axes([.42,.102,.45,.025]),orientation="horizontal",extend="both",
                 label="Change in transmission (percentage points)")
    (ROOT/"results").mkdir(exist_ok=True)
    fig.savefig(ROOT/"results/artifacts.png",dpi=125)


if __name__=="__main__":
    main()
