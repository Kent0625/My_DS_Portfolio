"""Frozen Part 3 F7 checkpoint arms and independent ridge LOBO/sample-efficiency study."""
import argparse, copy, json, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from model import Fusion
from verify import inputs, metrics, FIELDS

CFG=json.loads(Path(__file__).with_name("experiment.json").read_text())
def kernel(kind,seed):
    g=torch.Generator().manual_seed(seed)
    k=torch.randn(256,generator=g)
    if kind=="he":return k*(2/256)**.5
    if kind=="xavier":return k*(2/257)**.5
    if kind=="programmed":
        k=torch.ones(256);k[:128]=-1
    else:k-=k.mean()
    return k/k.norm()

class OutputBranch(nn.Module):
    def __init__(self,base,kind,trainable,seed,x,tr):
        super().__init__()
        self.output=copy.deepcopy(base.output).requires_grad_(True)
        self.scale,self.offset=base.scale,base.offset
        self.kind=kind
        if kind!="none":
            self.k=nn.Parameter(kernel(kind,seed),requires_grad=trainable)
            response=x[tr]@self.k.detach()
            self.register_buffer("mu",response.mean())
            self.register_buffer("sd",response.std().clamp_min(.00001))
            self.coeff=nn.Parameter(torch.zeros(1))
    def forward(self,h,x):
        z=self.output(h).flatten()
        if self.kind!="none":z=z+self.coeff*((x@self.k-self.mu)/self.sd)
        return self.scale*z+self.offset

def run(root,out):
    cfg=CFG;torch.set_num_threads(cfg["torch_threads"])
    data,_,_=inputs(root); y=torch.tensor(data.se_diopters.values,dtype=torch.float32)
    cache=np.load(out/"private_cache.npz");h=torch.from_numpy(cache["embedding"]);x=torch.from_numpy(cache["pixels"])
    tr,va,te=[torch.as_tensor(np.flatnonzero(data.split==s)) for s in ["train","val","test"]]
    base=Fusion(root/"results1/best_fusion_F7.keras").requires_grad_(False)
    epochs=[];stats=[];preds=[]
    for seed in cfg["seeds"]:
        for label,kind,learn in [("continued","none",False),("random_fixed","matched",False),("written_fixed","programmed",False),
                ("matched_train","matched",True),("written_train","programmed",True),("he_train","he",True),("xavier_train","xavier",True)]:
            mod=OutputBranch(base,kind,learn,seed,x,tr)
            opt=torch.optim.Adam([v for v in mod.parameters() if v.requires_grad],lr=cfg["lr"])
            gen=torch.Generator().manual_seed(seed)
            best=float("inf"); start=time.perf_counter()
            for epoch in range(cfg["epochs"]+1):
                if epoch:
                    for batch in tr[torch.randperm(len(tr),generator=gen)].split(cfg["batch_size"]):
                        opt.zero_grad();(mod(h[batch],x[batch])-y[batch]).abs().mean().backward();opt.step()
                with torch.no_grad():
                    train_mae=(mod(h[tr],x[tr])-y[tr]).abs().mean().item()
                    val=metrics(y[va].numpy(),mod(h[va],x[va]).numpy())
                epochs.append(dict(method=label,seed=seed,epoch=epoch,train_mae=train_mae,**val))
                if val["mae"]<best:
                    best=val["mae"];best_epoch=epoch;state=copy.deepcopy(mod.state_dict())
                if epoch-best_epoch>=cfg["patience"]:break
            seconds=time.perf_counter()-start;mod.load_state_dict(state)
            torch.save(state,out/f"private_{label}_{seed}.pt")
            with torch.no_grad():p=mod(h[te],x[te]).numpy()
            stats.append(dict(method=label,seed=seed,best_epoch=best_epoch,epochs_run=epoch,seconds=seconds,
                              trainable=sum(v.numel() for v in mod.parameters() if v.requires_grad),
                              parameters=sum(v.numel() for v in base.parameters())+(257 if kind!="none" else 0),
                              **metrics(y[te].numpy(),p)))
            preds.append(pd.DataFrame(dict(instance_id=data.instance_id.iloc[te].values,base_image=data.base_image.iloc[te].values,
                        target=y[te].numpy(),prediction=p,method=label,seed=seed)))
    pd.DataFrame(epochs).to_csv(out/"epochs.csv",index=False);pd.DataFrame(stats).to_csv(out/"fusion.csv",index=False)
    pd.concat(preds).to_csv(out/"predictions.csv",index=False)
    # For LOBO no learned checkpoint is used. Freeze alpha before evaluating folds.
    rows=[];tab=data[FIELDS[:5]].to_numpy();groups=data.base_image.to_numpy();target=y.numpy()
    for held in sorted(set(groups)):
        test=groups==held;pool=np.flatnonzero(~test)
        for seed in cfg["seeds"]:
            rng=np.random.default_rng(seed);order=rng.permutation(pool)
            bases=rng.permutation(sorted(set(groups[pool])))
            for axis in ["sequences","bases"]:
                for frac in cfg["subset_fractions"]:
                    train=(order[:max(1,round(frac*len(order)))] if axis=="sequences" else
                           pool[np.isin(groups[pool],bases[:max(1,round(frac*len(bases)))])])
                    for kind in ["none","matched","programmed"]:
                        a=tab if kind=="none" else np.column_stack([tab,(x@kernel(kind,seed)).numpy()])
                        m=make_pipeline(StandardScaler(),Ridge(alpha=1)).fit(a[train],target[train]);p=m.predict(a[test])
                        rows.append(dict(held=held,seed=seed,axis=axis,fraction=frac,n_train=len(train),bases=len(set(groups[train])),
                                         method=kind,**metrics(target[test],p)))
    pd.DataFrame(rows).to_csv(out/"grouped.csv",index=False)
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("root",type=Path);ap.add_argument("out",type=Path);args=ap.parse_args()
    run(args.root,args.out)
