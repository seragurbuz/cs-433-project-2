"""Default geometry CNN with randomized input artifacts before standardization."""
import csv
import math
import time
import torch
from torch.nn import functional as F
from experiments.sparse_cnn import train as base
from experiments.shared.cv_split import fold_ids
from .train_grid import RUNS
from .optics import angles, throughput


def train(x,y,fold,tr,va,te,mode):
    path = RUNS/mode/"sparse_71"/f"fold{fold}"
    path.mkdir(parents=True, exist_ok=True)
    if (path/"test.csv").exists():
        return
    torch.manual_seed(71)
    train_ids, valid, test = [torch.as_tensor(a,device=x.device) for a in (tr,va,te)]
    mu = x[train_ids].mean(0)
    scale = x[train_ids].std(0).clamp_min(.025)
    target = base.encode(y)
    net = base.Direct([18],48).to(x.device,memory_format=torch.channels_last)
    lr = torch.tensor(.0003,device=x.device)
    opt = torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=.01,fused=True,capturable=True)
    n = base.BATCH
    ids = train_ids[:n].clone()
    theta = angles(x.device)
    def step():
        opt.zero_grad(set_to_none=True)
        batch = x[ids]
        r = torch.rand((n, 4),device=x.device)
        # Half clean, one quarter single interface, one quarter two-interface window.
        faces = (r[:,0:1]>.5).float() + (r[:,0:1]>.75).float()
        gain = throughput(1.35+.3*r[:,1:2],faces,theta)
        batch = batch*gain[:,None,:]
        if mode == "mixed":
            # Per-trace drift, shared by all wavelengths of that trace.
            kind = r[:,2:3,None]
            drift = torch.randn((n,1,18),device=x.device)
            batch = batch*(1+drift*.05*(kind<.25)) + drift*.02*(kind>.75)
            sd = .004 + .016*r[:,3:4,None]
        else:
            sd = .006
        batch = batch + sd*torch.randn_like(batch)
        z = net((batch-mu)/scale)
        loss = F.smooth_l1_loss(z,target[ids],beta=.08)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,foreach=True)
        opt.step()
        return loss

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for batch in train_ids[:3*n].split(n):
            ids.copy_(batch)
            step()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        loss = step()
    best = math.inf
    start = time.perf_counter()
    with (path/"history.csv").open("w",newline="") as file:
        w = csv.writer(file)
        w.writerow(["epoch","lr","last_batch_loss","val_mae","pass5","pass10","pass20","pass50","elapsed_s"])
        for epoch in range(1,251):
            rate = .0018*min(epoch/8,1)*(.015+.985*.5*(1+math.cos(math.pi*epoch/250)))
            lr.fill_(rate)
            net.train()
            for b in train_ids[torch.randperm(len(tr),device=x.device)].split(n):
                ids.copy_(b)
                graph.replay()
            if epoch%10==0:
                net.eval()
                with torch.no_grad():
                    values = base.stats(base.decode(net((x[valid]-mu)/scale)),y[valid])
                assert math.isfinite(values[0])
                w.writerow([epoch,rate,loss.item(),*values,time.perf_counter()-start])
                file.flush()
                if values[0] < best:
                    best = values[0]
                    torch.save(dict(weights=net.state_dict(),epoch=epoch,
                        settings=dict(width=48,seed=71,epochs=250,mode="sparse",artifact=mode,lr=.0018),
                        train_ids=train_ids,val_ids=valid,test_ids=test,centers=[mu],scales=[scale],
                        channels=[18],val_mae=best),path/"best.pt")
    state = torch.load(path/"best.pt",weights_only=True)
    net.load_state_dict(state["weights"])
    net.eval()
    with torch.inference_mode():
        for split,index in [("val",valid),("test",test)]:
            pred = torch.cat([base.decode(net((x[ii]-mu)/scale)) for ii in index.split(200)])
            print(mode,fold,split,state["epoch"],base.stats(pred,y[index]),flush=True)
            with (path/f"{split}.csv").open("w",newline="") as file:
                w = csv.writer(file)
                w.writerow(["fold","geometry_id",*base.NAMES])
                w.writerows((fold,int(i),*p) for i,p in zip(index.cpu().numpy(),pred.cpu().numpy(),strict=True))


def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.allow_tf32 = True
    (x,),y = base.load("sparse")
    for mode in ["fresnel","mixed"]:
        for split in fold_ids(len(y)):
            train(x,y,*split,mode)
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
