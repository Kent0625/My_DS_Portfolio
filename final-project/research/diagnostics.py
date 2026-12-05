"""Analyze the historical predictions and test image-channel perturbations on the audited checkpoint."""
import sys, time
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from verify import Fusion, FIELDS, inputs, metrics

def run(root,out):
    torch.set_num_threads(4)
    data,x,f=inputs(root);tr=np.flatnonzero(data.split=="train");te=np.flatnonzero(data.split=="test")
    d=data.iloc[te].reset_index(drop=True);y=d.se_diopters.to_numpy()
    summaries=[]
    for file in ["cnn","mlp","fusion"]:
        p=pd.read_csv(root/f"results1/{file}_test_predictions.csv").set_index("instance_id").loc[d.instance_id]
        assert np.allclose(p.se_true,y)
        for name in p.filter(like="se_pred"):
            summaries.append(dict(method=name,**metrics(y,p[name].values)))
    tab=data[FIELDS[:5]].to_numpy()
    m=make_pipeline(StandardScaler(),Ridge(alpha=1)).fit(tab[tr],data.se_diopters.iloc[tr])
    summaries.append(dict(method="ridge_F5",**metrics(y,m.predict(tab[te]))))
    pd.DataFrame(summaries).to_csv(out/"historical.csv",index=False)
    net=Fusion(root/"results1/best_fusion_F7.keras").eval()
    g=torch.Generator().manual_seed(2026)
    scores=[];rows=[]
    with torch.inference_mode():
        for condition in ["clean","gain_0.85","gain_1.15","noise_0.9_DN","shift_3px","blur_sigma_1px"]:
            preds=[]
            for batch in np.array_split(te,52):
                a=torch.tensor(x[batch],dtype=torch.float32)/255
                if condition.startswith("gain"):a=(a*float(condition.split("_")[1])).clamp(0,1)
                if condition.startswith("noise"):a=(a+torch.randn(a.shape,generator=g)*.9/255).clamp(0,1)
                if condition.startswith("shift"):a=torch.nn.functional.pad(a,(3,0,0,0),"reflect")[:,:,:,:96]
                if condition.startswith("blur"):
                    a=torch.from_numpy(np.stack([[cv2.GaussianBlur(frame,(5,5),1) for frame in seq] for seq in a.numpy()]))
                preds.extend(net(a,f[batch]).tolist())
            scores.append(dict(condition=condition,**metrics(y,np.array(preds))))
            if condition=="clean":
                d=d.assign(prediction=preds,error=np.array(preds)-y)
                q=data.brightness_mean.iloc[tr].quantile([1/3,2/3]).tolist()
                for field,labels in [("base",d.base_image),("target_D",pd.cut(y,[-np.inf,-3,-.5,.5,3,np.inf])),
                                     ("brightness",pd.cut(d.brightness_mean,[-np.inf,*q,np.inf]))]:
                    for group,part in d.groupby(labels,observed=True):
                        rows.append(dict(field=field,group=str(group),n=len(part),**metrics(part.se_diopters.values,part.prediction.values)))
                d.iloc[d.error.abs().nlargest(10).index][["instance_id","base_image","se_diopters","prediction","error"]].to_csv(out/"largest_errors.csv",index=False)
    pd.DataFrame(scores).to_csv(out/"stress.csv",index=False)
    pd.DataFrame(rows).to_csv(out/"subgroups.csv",index=False)

if __name__=="__main__":run(Path(sys.argv[1]),Path(sys.argv[2]))
