"""Apply the fitted local ensemble to new image pairs, without query metadata."""
import argparse
import csv
import json
import time

import numpy as np
from threadpoolctl import threadpool_limits
from experiments.sparse_cnn.baseline.common import load_data
from experiments.shared.cv_split import fold_ids
from .kernel import DIMS, HERE
from .predict import LocalRegressor, combine


class ImageModel:
    """A reusable training-image bank with fold-specific validation settings."""

    def __init__(self, train_scans, dimensions, choices):
        self.selected={d:[(tuple(s),k,reg,power) for s,k,reg,power in choices[d]] for d in DIMS}
        self.recipes={item for recipes in self.selected.values() for item in recipes}
        self.models={sig:LocalRegressor(train_scans,dimensions,sig)
                     for sig in sorted({r[0] for r in self.recipes})}

    def predict(self, scans):
        """Return an N × 3 array of period, width and height in nanometers."""
        scans=np.asarray(scans)
        if scans.ndim==3 and scans.shape==(2,61,9):
            scans=scans[None]
        if scans.shape[1:] not in ((2,61,9),(1098,)) or not np.isfinite(scans).all():
            raise ValueError("Expected a finite N x 2 x 61 x 9 TE/TM array or N x 1098 flattened rows.")
        results={}
        for sig,model in self.models.items():
            recipes=[r for r in self.recipes if r[0]==sig]
            G,Y=model.neighborhood(scans,max(r[1] for r in recipes))
            for r in recipes:
                results[r]=combine(G,Y,*r[1:])
        out=np.column_stack([np.median([results[r][:,j] for r in self.selected[d]],axis=0)
                             for j,d in enumerate(DIMS)])
        out[:,1]=np.clip(out[:,1],np.maximum(.2*out[:,0],60),np.minimum(.8*out[:,0],out[:,0]-60))
        return out


def load_model(fold=1):
    geometry,features,_=load_data()
    _,train,_,_=next(s for s in fold_ids(len(geometry)) if s[0]==fold)
    choices=json.loads((HERE/f"selection_fold{fold}.json").read_text())
    return ImageModel(features["BOTH"][train],geometry[train],choices)


def verify():
    """Reconstruct the saved estimates by querying one image at a time."""
    geometry,features,_=load_data()
    details=[]
    for fold,train,val,test in fold_ids(len(geometry)):
        model=load_model(fold)
        with (HERE/f"predictions_fold{fold}.csv").open() as f:
            records=list(csv.DictReader(f))
        np.testing.assert_array_equal([int(r["geometry_id"]) for r in records],test)
        expected=np.asarray([[float(r[d]) for d in DIMS] for r in records])
        check=np.arange(0,1000,100)
        times=[]
        for i in check:
            x=features["BOTH"][test[i]].reshape(2,61,9)
            start=time.perf_counter()
            pred=model.predict(x)[0]
            times.append(1000*(time.perf_counter()-start))
            np.testing.assert_allclose(pred,expected[i],rtol=0,atol=1e-7)
        details.append(dict(fold=fold,queries=len(check),med_ms=float(np.median(times))))
        print(details[-1],flush=True)
        del model
    (HERE/"single_check.json").write_text(json.dumps(details,indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--input",help="NumPy array of TE/TM image pairs in wavelength-first order")
    parser.add_argument("--fold",type=int,choices=range(1,6),default=1)
    parser.add_argument("--verify",action="store_true")
    args=parser.parse_args()
    with threadpool_limits(limits=2):
        if args.verify:
            verify()
        elif args.input:
            print(load_model(args.fold).predict(np.load(args.input,allow_pickle=False)))
        else:
            parser.error("Supply --input or --verify")
