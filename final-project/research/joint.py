"""Train both Part 3 branches jointly in a paired small-data filter ablation."""
import copy,sys,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from experiments import CFG,kernel
from first_layer import initialize
from verify import Fusion,FIELDS,inputs,metrics

def main(root,out):
    torch.set_num_threads(4)
    df,frames,_=inputs(root);split=pd.read_csv(out/"pilot_split.csv").merge(df[["instance_id"]].reset_index(),on="instance_id",validate="one_to_one")
    tr=split.loc[split.split=="train","index"].values;va=split.loc[split.split=="val","index"].values
    te=np.flatnonzero(df.split=="test");indices=np.r_[tr,va,te]
    a=torch.from_numpy(np.array(frames[indices])).float()/255
    x=torch.from_numpy(np.load(out/"private_cache.npz")["pixels"][indices])
    t=torch.tensor(df.iloc[indices][FIELDS].values,dtype=torch.float32);t[:,[1,3,6]]=torch.log1p(t[:,[1,3,6]])
    y=torch.tensor(df.se_diopters.iloc[indices].values,dtype=torch.float32)
    tr=torch.arange(len(tr));va=torch.arange(len(tr),len(tr)+len(va));te=torch.arange(len(tr)+len(va),len(indices))
    sd=t[tr].std(0,unbiased=False);t=(t-t[tr].mean(0))/sd.masked_fill(sd==0,1)
    rows=[];hist=[]
    for seed in CFG["seeds"]:
        for method in ["none","matched","programmed"]:
            model=Fusion(root/"results1/best_fusion_F7.keras");initialize(model,"xavier",seed)
            model.offset=float(y[tr].mean());model.scale=float(y[tr].std(unbiased=False))
            z=x@kernel(method,seed);z=(z-z[tr].mean())/z[tr].std().clamp_min(.00001)
            beta=nn.Parameter(torch.zeros(1))
            def predict(ix):
                p=model(a[ix],t[ix])
                return p if method=="none" else p+model.scale*beta*z[ix]
            params=list(model.parameters())+([] if method=="none" else [beta])
            opt=torch.optim.Adam(params,lr=.001);gen=torch.Generator().manual_seed(seed);torch.manual_seed(seed)
            best=float("inf");start=time.perf_counter()
            for epoch in range(4):
                if epoch:
                    model.train()
                    for ix in tr[torch.randperm(len(tr),generator=gen)].split(16):
                        opt.zero_grad();(predict(ix)-y[ix]).abs().mean().backward();opt.step()
                model.eval()
                with torch.no_grad():val=metrics(y[va].numpy(),torch.cat([predict(ix) for ix in va.split(8)]).numpy())
                hist.append(dict(seed=seed,method=method,epoch=epoch,**val))
                if val["mae"]<best:
                    best=val["mae"];chosen=epoch;state=copy.deepcopy(model.state_dict());c=beta.detach().clone()
            elapsed=time.perf_counter()-start
            model.load_state_dict(state);beta.data.copy_(c)
            with torch.no_grad():p=torch.cat([predict(ix) for ix in te.split(8)]).numpy()
            rows.append(dict(seed=seed,method=method,best_epoch=chosen,seconds=elapsed,trainable=sum(v.numel() for v in params),
                total_weights=sum(v.numel() for v in params)+(0 if method=="none" else 256),**metrics(y[te].numpy(),p)))
            pd.DataFrame(rows).to_csv(out/"joint.csv",index=False)
            pd.DataFrame(hist).to_csv(out/"joint_epochs.csv",index=False)
            print(seed,method,chosen,flush=True)
if __name__=="__main__":main(Path(sys.argv[1]),Path(sys.argv[2]))
