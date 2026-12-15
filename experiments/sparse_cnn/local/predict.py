"""Direct prediction using regularized locally linear image reconstruction weights.

Input channels are TE then TM. The last two axes are 61 wavelengths and 9 angles.
No simulator, learned forward model, test-time geometry optimization or metadata.
"""
import argparse
import time
import json
import numpy as np
from scipy.ndimage import gaussian_filter
from threadpoolctl import threadpool_limits
from experiments.sparse_cnn.baseline.common import load_data
from experiments.shared.cv_split import fold_ids
from .kernel import DIMS, HERE, save, stats


def smooth(raw,sig):
    x=np.asarray(raw,dtype=np.float64).reshape(len(raw),2,61,9)
    return gaussian_filter(x,(0,0,*sig)).reshape(len(raw),-1)


class LocalRegressor:
    """Lazily retain images and labels in a training-only reference bank."""
    def __init__(self, train_images, train_y, sigma=(1.1,.8)):
        self.sigma=sigma
        X=smooth(train_images,sigma)
        self.mean=X.mean(axis=0)
        self.scale=np.maximum(X.std(axis=0),1.e-5)
        self.X=(X-self.mean)/self.scale
        self.y=np.asarray(train_y,dtype=np.float64)
        assert self.y.shape==(len(X),3)
        self.squared=np.einsum("ij,ij->i",self.X,self.X)

    def neighborhood(self, query, k):
        q=(smooth(query,self.sigma)-self.mean)/self.scale
        # The neighbors and coefficients depend only on measured images.
        distance=-2*(q@self.X.T)
        distance+=self.squared[None,:]
        distance+=np.einsum("ij,ij->i",q,q)[:,None]
        ids=np.argpartition(distance,k-1,axis=1)[:,:k]
        ids=np.take_along_axis(ids,np.argsort(np.take_along_axis(distance,ids,axis=1),axis=1),axis=1)
        # Block to limit memory. The Gram matrix is over *neighbors*, not geometries.
        gram=np.empty((len(query),k,k))
        for start in range(0,len(query),48):
            ix=slice(start,start+48)
            delta=self.X[ids[ix]]-q[ix,None,:]
            gram[ix]=delta@delta.transpose(0,2,1)
        return gram,self.y[ids]

    def predict(self, query, k=20, reg=.025, power=1):
        return combine(*self.neighborhood(query,k),k,reg,power)


def combine(gram,targets,k,reg,power):
    G=gram[:,:k,:k].copy()
    ix=np.arange(k)
    d=np.maximum(G[:,ix,ix],1e-12)
    G[:,ix,ix]+=reg*d*(d/d[:,0:1])**(power-1)
    weights=np.linalg.solve(G,np.ones((len(G),k,1)))[:,:,0]
    weights/=weights.sum(axis=1,keepdims=True)
    pred=np.einsum("ij,ijk->ik",weights,targets[:,:k,:])
    period=np.clip(pred[:,0],200,1000)
    width=np.clip(pred[:,1],np.maximum(60,.2*period),np.minimum(period-60,.8*period))
    return np.column_stack((period,width,np.clip(pred[:,2],100,1200)))


SIGMAS=[(0,0),(1.1,.8),(2,1.8),(.65,1.3),(1.8,.45),(3.,1.),(1.45,2.8)]
SETTINGS=[(20,.025,1),(10,.025,1),(12,.005,2),(20,.005,2),(36,.005,2),
          (36,.001,3),(36,.01,3),(24,.015,2),(36,.002,1),(20,.001,1),
          (12,.001,1),(36,.025,1),(36,.001,4),(36,.0001,3)]


def run(pilot):
    geometry,features,_=load_data()
    X=features["BOTH"]
    outputs=[]
    scores=[]
    validation=[]
    all_cases=[]
    for fold,train,val,test in fold_ids(len(geometry)):
        np.testing.assert_array_equal(np.sort(np.r_[train,val,test]),np.arange(5000))
        if pilot:
            for sig in SIGMAS:
                regressor=LocalRegressor(X[train],geometry[train],sig)
                G,Y=regressor.neighborhood(X[val],max(s[0] for s in SETTINGS))
                for k,reg,power in SETTINGS:
                    pred=combine(G,Y,k,reg,power)
                    validation.append(dict(sigma_wave=sig[0],sigma_angle=sig[1],k=k,reg=reg,power=power,
                                           **stats(geometry[val],pred)))
            save(HERE/"local_pilot.csv",validation)
            for result in sorted(validation,key=lambda row:row["mae_nm"])[:8]:
                print(result)
            return
        # Repeat the entire hyperparameter selection independently inside each fold.
        recipes=[]
        preds=[]
        for sig in SIGMAS:
            regressor=LocalRegressor(X[train],geometry[train],sig)
            G,Y=regressor.neighborhood(X[val],max(s[0] for s in SETTINGS))
            for s in SETTINGS:
                recipes.append((sig,*s))
                preds.append(combine(G,Y,*s))
        errors=np.abs(np.stack(preds)-geometry[val]).mean(axis=1)
        best=np.argsort(errors,axis=0,kind="stable")[:7,:]
        chosen={d:[recipes[i] for i in best[:,j]] for j,d in enumerate(DIMS)}
        (HERE/f"selection_fold{fold}.json").write_text(json.dumps(chosen,indent=2)+"\n")
        for i,(sig,k,reg,power) in enumerate(recipes):
            validation.append(dict(fold=fold,sigma_wave=sig[0],sigma_angle=sig[1],k=k,reg=reg,power=power,
                                   **stats(geometry[val],preds[i])))
        selected={recipes[i] for i in best.flatten()}
        fixed=((1.8,.45),12,.005,2)
        raw=((0,0),12,.005,2)
        methods={}
        predictions={}
        for sig in SIGMAS:
            subset=[r for r in selected|{fixed,raw} if r[0]==sig]
            if not subset:
                continue
            regressor=LocalRegressor(X[train],geometry[train],sig)
            G,Y=regressor.neighborhood(X[test],max(r[1] for r in subset))
            if sig==(0,0):
                methods["nearest"]=Y[:,0]
            for recipe in subset:
                predictions[recipe]=combine(G,Y,*recipe[1:])
        methods["raw_local"]=predictions[raw]
        methods["fixed_smooth"]=predictions[fixed]
        methods["selected"]=np.column_stack([np.median([predictions[recipes[i]][:,j] for i in best[:,j]],axis=0)
                                             for j in range(3)])
        methods["selected"][:,1]=np.clip(methods["selected"][:,1],
                                         np.maximum(.2*methods["selected"][:,0],60),
                                         np.minimum(.8*methods["selected"][:,0],methods["selected"][:,0]-60))
        for name,pred in methods.items():
            assert pred.shape==(1000,3) and np.isfinite(pred).all()
            scores.append(dict(fold=fold,model=name,**stats(geometry[test],pred)))
        all_cases.append((test,methods))
        cases=[dict(fold=fold,geometry_id=int(gid),**dict(zip(DIMS,row))) for gid,row in zip(test,methods["selected"],strict=True)]
        outputs.extend(cases)
        save(HERE/f"predictions_fold{fold}.csv",cases)
        print(fold,stats(geometry[test],methods["selected"]),flush=True)
    ids=np.concatenate([part[0] for part in all_cases])
    np.testing.assert_array_equal(np.sort(ids),np.arange(5000))
    for name in methods:
        pred=np.concatenate([part[1][name] for part in all_cases])
        scores.append(dict(fold="all",model=name,**stats(geometry[ids],pred)))
        if name!="selected":
            save(HERE/f"{name}.csv",[dict(fold=j//1000+1,geometry_id=int(i),**dict(zip(DIMS,row)))
                                      for j,(i,row) in enumerate(zip(ids,pred,strict=True))])
    save(HERE/"predictions.csv",outputs)
    save(HERE/"summary.csv",scores)
    save(HERE/"validation.csv",validation)
    print(scores[-1],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--pilot",action="store_true")
    with threadpool_limits(limits=2):
        run(parser.parse_args().pilot)
