"""Direct image regression using global kernels and local affine interpolation."""
from pathlib import Path
import csv
import time

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.ndimage import gaussian_filter
from threadpoolctl import threadpool_limits
from experiments.sparse_cnn.baseline.common import load_data
from experiments.shared.cv_split import fold_ids

HERE = Path(__file__).resolve().parent
DIMS = ["period", "width", "height"]


def save(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def stats(truth, pred):
    err = np.abs(pred - truth)
    return dict(n=len(err), mae_nm=err.mean(), **dict(zip([d+"_mae_nm" for d in DIMS],err.mean(0))),
                **{f"within{t}":int(np.count_nonzero(err.max(axis=1)<=t)) for t in [5,10,20,50]})


def maps(X):
    x = X.reshape(len(X),2,61,9)
    yield "raw", X
    smooth = gaussian_filter(x,(0,0,1.1,.80))
    yield "smooth", smooth
    yield "spectra", np.concatenate([x.mean(3), x.std(3), x.mean(2), x.std(2)],axis=2)
    # Fourier magnitudes describe fringe spacing as well as absolute pixel location.
    fft = np.abs(np.fft.rfft(x,axis=2))[:,:,1:,:]
    yield "fft", np.log1p(fft)
    yield "detail", x-smooth
    yield "angular", np.diff(smooth,axis=3)
    yield "coarse",gaussian_filter(x,(0,0,2,1.8))[:,:,::2,::2]


def distance(Z, n):
    z=Z.reshape(len(Z),-1).astype(np.float64)
    z-=z[:n].mean(axis=0)
    z/=np.maximum(z[:n].std(axis=0),1e-5)
    z/=np.sqrt(z.shape[1])
    norm=np.einsum("ij,ij->i",z,z)
    d=z@z[:n].T
    d*=-2
    d+=norm[:,None]
    d+=norm[None,:n]
    d.clip(0,None,out=d)
    np.fill_diagonal(d,0.)
    return d


def local(dist, Y, k, reg):
    n=len(Y)
    # Fit a weighted affine combination of neighboring TRAINING targets.
    ids = np.argsort(dist[n:], axis=1, kind="stable")[:,:k]
    d=np.take_along_axis(dist[n:],ids,axis=1)
    gram=(d[:,:,None]+d[:,None,:]-dist[ids[:,:,None],ids[:,None,:]])*.5
    diag=np.arange(k)
    gram[:,diag,diag]+=reg*d
    weights=np.linalg.solve(gram,np.ones((*ids.shape,1)))[:,:,0]
    weights/=weights.sum(axis=1,keepdims=True)
    return np.einsum("ij,ijk->ik",weights,Y[ids])


def gp(dist,Y,order,scale,nugget):
    n=len(Y)
    if order=="rbf":
        K=np.exp(-dist/scale)
    elif order=="power":
        K=4-dist**scale
        # Use a positive semidefinite, training-centered distance kernel.
        K-=K[:n].mean(axis=0)[None,:]
        K-=K.mean(axis=1)[:,None]
        K+=1
    else:
        u=np.sqrt(dist)/scale
        K=np.exp(-u)
        if order=="mat3":
            K*=1+u
    K[np.arange(n),np.arange(n)]+=nugget
    center=Y.mean(axis=0)
    factor=cho_factor(K[:n].T,check_finite=False,overwrite_a=True)
    return K[n:]@cho_solve(factor,Y-center,check_finite=False)+center


def estimates(X, training_y):
    n=len(training_y)
    p,w,h=training_y.astype(float).T
    Y=np.column_stack((p,w,h,w/p,np.log(p),np.log(h)))
    def decode(y):
        pp=np.clip(y[:,0],200,1000)
        ww=np.clip(y[:,1],np.maximum(60,.2*pp),np.minimum(.8*pp,pp-60))
        return np.column_stack((pp,ww,np.clip(y[:,2],100,1200)))
    combined=None
    weights={"raw":.25,"smooth":.2,"spectra":.12,"fft":.12,"detail":.1,"angular":.1,"coarse":.11}
    for name,feature in maps(X):
        D=distance(feature,n)
        if combined is None:
            combined=D*weights[name]
        else:
            combined+=D*weights[name]
        yield name+"_mat3",decode(gp(D,Y,"mat3",.8,1e-4))
        if name in ["raw","smooth","coarse"]:
            yield name+"_local",decode(local(D,Y,20,.025))
        if name=="raw":
            yield "nearest",training_y[D[n:].argmin(axis=1)]
            for kind,scale in [("rbf",2),("power",.8),("exp",1)]:
                yield f"raw_{kind}",decode(gp(D,Y,kind,scale,1e-5))
    for kind,scale in [("rbf",4),("mat3",1),("power",.9),("exp",1)]:
        yield "mixed_"+kind, decode(gp(combined,Y,kind,scale,1e-5))
    for k in [10,40,80]:
        yield f"mixed_local{k}",decode(local(combined,Y,k,.025))


def run():
    """Development only. No test cases or labels enter this exploratory comparison."""
    geometry,features,_=load_data()
    fold,train,val,_=next(fold_ids(len(geometry)))
    ids=np.r_[train,val]
    rows=[]
    start=time.perf_counter()
    for name,pred in estimates(features["BOTH"][ids],geometry[train]):
        assert pred.shape==(len(val),3) and np.isfinite(pred).all()
        score=stats(geometry[val],pred)
        rows.append(dict(fold=fold,method=name,**score))
        print(name,score["mae_nm"],time.perf_counter()-start,flush=True)
    save(HERE/"pilot.csv",rows)


if __name__=="__main__":
    with threadpool_limits(limits=2):
        run()
