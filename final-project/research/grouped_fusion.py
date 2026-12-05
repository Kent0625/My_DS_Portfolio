"""Fold-safe transfer control: one untrained fixed image encoder, freshly fitted fusion layers."""
import copy, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from experiments import CFG, kernel
from first_layer import initialize
from verify import Fusion, FIELDS, inputs, metrics

def run(root,out):
    torch.set_num_threads(2)
    df,frames,_=inputs(root)
    path=root/"results1/best_fusion_F7.keras"
    net=Fusion(path)
    initialize(net,"xavier",101)
    net.eval()
    encoded=[]
    with torch.no_grad():
        for batch in np.array_split(np.arange(len(df)),375):
            a=torch.tensor(frames[batch],dtype=torch.float32).reshape(-1,1,96,96)/255
            h=net.encoder(a.contiguous(memory_format=torch.channels_last)).mean((2,3))
            encoded.append(h.reshape(len(batch),5,-1).mean(1))
    image=torch.cat(encoded)
    tab=torch.tensor(df[FIELDS].values,dtype=torch.float32)
    tab[:,[1,3,6]]=torch.log1p(tab[:,[1,3,6]])
    pixels=torch.from_numpy(np.load(out/"private_cache.npz")["pixels"])
    y=torch.tensor(df.se_diopters.values,dtype=torch.float32)
    groups=df.base_image.to_numpy()
    records=[];manifest=[]
    for j,held in enumerate(sorted(set(groups))):
        rest=sorted(set(groups)-{held})
        valid=rest[j%len(rest)]
        te=np.flatnonzero(groups==held);va=np.flatnonzero(groups==valid)
        manifest.append(dict(test=held,val=valid,training=";".join(sorted(set(rest)-{valid}))))
        for seed in CFG["seeds"]:
            rng=np.random.default_rng(seed)
            pool=rng.permutation(np.flatnonzero(~np.isin(groups,[held,valid])))
            # Lower-data sweeps on the two historical test bases, full-size CV on all.
            fractions=CFG["subset_fractions"] if (df.loc[te,"split"]=="test").all() else [1.]
            for fraction in fractions:
                tr=pool[:round(len(pool)*fraction)]
                def standard(a):
                    sd=a[tr].std(0,unbiased=False)
                    return (a-a[tr].mean(0))/sd.masked_fill(sd<1e-7,1)
                h=standard(image);f=standard(tab)
                offset=y[tr].mean();scale=y[tr].std(unbiased=False)
                for method in ["none","matched","programmed"]:
                    torch.manual_seed(seed)
                    # All dense blocks are reset before fitting in this fold. No checkpoint encoder is used.
                    m=copy.deepcopy(net);initialize_heads(m)
                    coef=nn.Parameter(torch.zeros(1))
                    z=standard(pixels@kernel(method if method!="none" else "matched",seed))
                    def predict(ix):
                        v=m.fuse(torch.cat([m.image(h[ix]),m.tab(f[ix])],1))
                        out=m.output(v).flatten()
                        return (out+(coef*z[ix] if method!="none" else 0))*scale+offset
                    params=list(m.image.parameters())+list(m.tab.parameters())+list(m.fuse.parameters())+list(m.output.parameters())
                    if method!="none":params.append(coef)
                    opt=torch.optim.Adam(params,lr=.001);gen=torch.Generator().manual_seed(seed)
                    best=float("inf");tick=time.perf_counter()
                    for epoch in range(9):
                        if epoch:
                            m.train()
                            for batch in torch.as_tensor(tr)[torch.randperm(len(tr),generator=gen)].split(128):
                                if len(batch)<2:continue
                                opt.zero_grad();(predict(batch)-y[batch]).abs().mean().backward();opt.step()
                        m.eval()
                        with torch.no_grad():val=(predict(va)-y[va]).abs().mean().item()
                        if val<best:
                            best=val;chosen=epoch;state=copy.deepcopy(m.state_dict());c=coef.detach().clone()
                        if epoch-chosen>=3:break
                    m.load_state_dict(state);coef.data.copy_(c)
                    with torch.no_grad():scores=metrics(y[te].numpy(),predict(te).numpy())
                    records.append(dict(held=held,val=valid,seed=seed,fraction=fraction,n_train=len(tr),method=method,
                        selected=chosen,epochs_run=epoch,seconds=time.perf_counter()-tick,trainable=sum(p.numel() for p in params),**scores))
        pd.DataFrame(records).to_csv(out/"grouped_fusion.csv",index=False)
        pd.DataFrame(manifest).to_csv(out/"grouped_fusion_splits.csv",index=False)
        print("Completed fold",held,flush=True)

def initialize_heads(m):
    for part in [m.image,m.tab,m.fuse,m.output]:
        for layer in part.modules():
            if isinstance(layer,nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                if layer.bias is not None:nn.init.zeros_(layer.bias)
            elif isinstance(layer,nn.BatchNorm1d):layer.reset_parameters()

if __name__=="__main__":run(Path(sys.argv[1]),Path(sys.argv[2]))
