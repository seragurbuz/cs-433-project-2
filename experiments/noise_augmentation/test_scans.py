"""Matched held-out perturbations for trained Direct CNNs. No fitting on test inputs."""
import argparse
import numpy as np
import pandas as pd
import torch
from experiments.sparse_cnn import train as base
from experiments.shared.cv_split import fold_ids
from .train_grid import ROOT, RUNS, CONFIG, project
from .optics import angles, throughput

OUT = ROOT/"results"
STATIC = ["clean","face1","face2","face2_corrected"]
NOISY = ["gauss0.4","gauss1","gauss2","gauss5","uniform2","shot625","gain5",
         "offset2","face2_gauss1","face2_gauss1_corrected","face2_gauss1_mismatch"]


def corrupt(x, fold, rep):
    theta = angles(x.device)
    t = throughput(1.5, 1, theta)
    assert abs(t[0].item()-.96) < 1.e-6 and abs(t[1].item()-.96) < 1.e-6
    window = t.square()
    if rep == 0:
        yield "clean", x, 0.
        yield "face1", x*t, float(1-t.mean())
        yield "face2", x*window, float(1-window.mean())
        yield "face2_corrected", (x*window)/window, 0.
    g = torch.Generator(device=x.device).manual_seed(19721 + 10*fold + rep)
    normal = torch.randn(x.shape, device=x.device, generator=g)
    for sd in [.4, 1, 2, 5]:
        yield f"gauss{sd}", x+sd*.01*normal, 0.
    yield "uniform2", x+.02*np.sqrt(12)*(torch.rand(x.shape, device=x.device,generator=g)-.5), 0.
    yield "shot625", torch.poisson(x*625,generator=g)/625, 0.
    yield "gain5", x*(1+.05*torch.randn((len(x),1,18),device=x.device,generator=g)), 0.
    yield "offset2", x+.02*torch.randn((len(x),1,18),device=x.device,generator=g), 0.
    z = window*x+.01*normal
    yield "face2_gauss1", z, float(1-window.mean())
    yield "face2_gauss1_corrected", z/window, 0.
    yield "face2_gauss1_mismatch", z/throughput(1.45,2,theta), None


def get_models(label, fold, tr, va, te, device):
    nets = []
    for seed in ([71,72,73] if label == "ensemble" else [71]):
        if label in ("default","ensemble"):
            path = base.ROOT / f"sparse_{seed}" / f"fold{fold}"
        else:
            path = RUNS / label / "sparse_71" / f"fold{fold}"
        ck = torch.load(path/"best.pt", map_location=device, weights_only=True)
        for key, expected in zip(["train_ids","val_ids","test_ids"],[tr,va,te]):
            np.testing.assert_array_equal(ck[key].cpu().numpy(), expected)
        net = base.Direct(ck["channels"],ck["settings"]["width"])
        net.load_state_dict(ck["weights"])
        nets.append((net.to(device,memory_format=torch.channels_last).eval(),
                     ck["centers"][0],ck["scales"][0]))
    return nets


def predict(nets, x):
    rows = []
    for net, center, scale in nets:
        z = torch.cat([net((b-center)/scale) for b in x.split(200)])
        rows.append(base.decode(z))
    return torch.stack(rows).mean(0)


def metric(name, case, data, truth):
    err = np.abs(data[:,:,:3]-truth[None])
    mx = err.max(2)
    return dict(model=name, case=case, geometries=len(truth), repeats=len(data),
                pass5=100*(mx<=5).mean(), pass10=100*(mx<=10).mean(),
                pass20=100*(mx<=20).mean(), mae=err.mean(), period=err[:,:,0].mean(),
                width=err[:,:,1].mean(), height=err[:,:,2].mean(), p95_max=np.percentile(mx,95))


@torch.inference_mode()
def score(label, x, y):
    grid = CONFIG.get(label, ("full",))[0]
    scenarios = STATIC + NOISY
    if grid != "full":
        scenarios = ["clean","gauss1","gauss2","face2_gauss1_corrected"]
    predictions = {}
    for fold,tr,va,te in fold_ids(5000):
        nets = get_models(label,fold,tr,va,te,x.device)
        for rep in range(3):
            for case, z, _ in corrupt(x[te],fold,rep):
                if case not in scenarios:
                    continue
                p = predict(nets, project(z,grid)).cpu().numpy()
                if case not in predictions:
                    predictions[case] = np.full((1 if case in STATIC else 3,len(y),p.shape[1]), np.nan, np.float32)
                predictions[case][rep,te] = p
                if case == "clean" and label != "ensemble":
                    folder = (base.ROOT if label=="default" else RUNS/label) / "sparse_71" / f"fold{fold}"
                    stored = pd.read_csv(folder/"test.csv").set_index("geometry_id").loc[te,list(base.NAMES)]
                    np.testing.assert_allclose(p[:,:3],stored.values,rtol=0,atol=.003)
    assert set(predictions) == set(scenarios)
    stats = []
    for case, pred in predictions.items():
        assert np.isfinite(pred).all()
        s = metric(label,case,pred,y)
        stats.append(s)
    np.savez_compressed(OUT/f"{label}.npz", **predictions)
    table = pd.DataFrame(stats)
    table.to_csv(OUT/f"{label}.csv",index=False)
    print(table[["model","case","pass20","mae"]].round(3).to_string(index=False),flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("models",nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.allow_tf32 = True
    OUT.mkdir(exist_ok=True)
    (x,), y = base.load("sparse")
    assert torch.isfinite(x).all() and x.min() >= 0
    for label in args.models:
        score(label, x, y.cpu().numpy())


if __name__ == "__main__":
    main()
