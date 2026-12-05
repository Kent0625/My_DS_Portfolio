"""Small-budget, from-scratch initialization pilot on the full Part 3 fusion graph."""
import copy, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from experiments import CFG
from verify import Fusion, inputs, metrics

def initialize(model,method,seed):
    torch.manual_seed(seed)
    for layer in model.modules():
        if isinstance(layer,(nn.Conv2d,nn.Linear)):
            nn.init.xavier_uniform_(layer.weight)
            if layer.bias is not None: nn.init.zeros_(layer.bias)
        if isinstance(layer,(nn.BatchNorm1d,nn.BatchNorm2d)):layer.reset_parameters()
    first=model.encoder[0].weight
    with torch.no_grad():
        if method=="he":nn.init.kaiming_normal_(first)
        elif method!="xavier":
            # Same two selected channels for every comparison; other 30 retain Xavier.
            pair=first[:2].clone()
            if method.startswith("written"):
                pair.zero_();pair[:,:,0,:]=-1;pair[:,:,2,:]=1;pair[1].neg_()
            else:pair.normal_();pair-=pair.mean((2,3),keepdim=True)
            first[:2].copy_(pair/pair.flatten(1).norm(dim=1).view(2,1,1,1))
            if method.endswith("fixed"):
                first.register_hook(lambda grad: torch.cat([torch.zeros_like(grad[:2]),grad[2:]]))
    model.image.append(nn.Dropout(.2));model.tab.insert(3,nn.Dropout(.2))
def go(root,out,epochs=None):
    out.mkdir(parents=True,exist_ok=True)
    cfg=CFG["initialization_pilot"];torch.set_num_threads(CFG["torch_threads"])
    df,x,f=inputs(root);y=torch.tensor(df.se_diopters.values,dtype=torch.float32)
    rand=np.random.default_rng(876)
    tr=rand.choice(np.flatnonzero(df.split.eq("train")),cfg["train_sequences"],replace=False)
    va=rand.choice(np.flatnonzero(df.split.eq("val")),cfg["val_sequences"],replace=False)
    te=np.flatnonzero(df.split.eq("test"))
    df.loc[np.r_[tr,va],["instance_id","split","base_image"]].to_csv(out/"pilot_split.csv",index=False)
    # Refit scaler using only 64 training rows; affine rescaling cancels the full-training transform.
    sd=f[tr].std(0,unbiased=False);f=(f-f[tr].mean(0))/sd.masked_fill(sd==0,1)
    allx=torch.from_numpy(np.array(x[np.r_[tr,va,te]])).float()/255
    order=np.r_[tr,va,te];y=y[order];f=f[order]
    train=torch.arange(len(tr));val=torch.arange(len(tr),len(tr)+len(va));test=torch.arange(len(tr)+len(va),len(order))
    results=[]; histories=[]; predictions=[]
    for seed in CFG["seeds"]:
        for method in ("xavier","he","matched_train","written_train","matched_fixed","written_fixed"):
            m=Fusion(root/"results1/best_fusion_F7.keras");initialize(m,method,seed)
            m.scale=float(y[train].std(unbiased=False));m.offset=float(y[train].mean())
            torch.manual_seed(seed);gen=torch.Generator().manual_seed(seed)
            opt=torch.optim.Adam(m.parameters(),lr=.001);best=np.inf
            start=time.perf_counter()
            for epoch in range((epochs or cfg["epochs"])+1):
                loss_total=0.
                if epoch:
                    m.train()
                    for ix in train[torch.randperm(len(train),generator=gen)].split(cfg["batch_size"]):
                        opt.zero_grad();loss=(m(allx[ix],f[ix])-y[ix]).abs().mean()
                        loss.backward();opt.step();loss_total+=float(loss.detach())*len(ix)
                m.eval()
                with torch.no_grad():
                    p=torch.cat([m(allx[ix],f[ix]) for ix in val.split(8)]).numpy()
                scores=metrics(y[val].numpy(),p);histories.append(dict(seed=seed,method=method,epoch=epoch,
                    train_mae=loss_total/len(train) if epoch else np.nan,**scores))
                if scores["mae"]<best:
                    best=scores["mae"];state=copy.deepcopy(m.state_dict());selected=epoch
            elapsed=time.perf_counter()-start;m.load_state_dict(state)
            with torch.no_grad():
                p=torch.cat([m(allx[ix],f[ix]) for ix in test.split(8)]).numpy()
            results.append(dict(seed=seed,method=method,best_epoch=selected,seconds=elapsed,**metrics(y[test].numpy(),p)))
            predictions.append(pd.DataFrame(dict(instance_id=df.instance_id.iloc[te].values,base_image=df.base_image.iloc[te].values,
                target=y[test].numpy(),prediction=p,seed=seed,method=method)))
            pd.concat(predictions).to_csv(out/"pilot_predictions.csv",index=False)
            pd.DataFrame(results).to_csv(out/"pilot.csv",index=False)
            pd.DataFrame(histories).to_csv(out/"pilot_epochs.csv",index=False)
            print(seed,method,selected,round(elapsed,2),flush=True)
if __name__=="__main__":go(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]) if len(sys.argv)>3 else None)
