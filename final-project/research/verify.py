"""Audit identity and checkpoint replay, then cache embeddings locally for paired experiments."""
import argparse, hashlib, json, platform, time
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import torch
from model import Fusion

FIELDS=["pupil_diameter_mm_mean","pupil_diameter_mm_var","brightness_mean","brightness_var","working_distance_mm_mean","gradient_slope_mean","gradient_slope_var"]
def metrics(y,p):
    e=np.asarray(p)-np.asarray(y); a=abs(e)
    return dict(mae=a.mean(),rmse=np.sqrt(np.mean(e**2)),median_ae=np.median(a),
                r2=1-np.sum(e**2)/np.sum((y-np.mean(y))**2) if np.std(y)>0 else None,
                bias=e.mean(),**{f"within_{int(k*100)}":100*np.mean(a<=k) for k in (.25,.5,1)})
def inputs(root):
    sim=root/"simulation_output1"; res=root/"results1"
    data=pd.read_csv(sim/"data.csv").merge(pd.read_csv(res/"splits.csv"),on=["instance_id","base_image","category","se_diopters"],validate="one_to_one",how="outer",indicator=True)
    assert data._merge.eq("both").all() and data.groupby("base_image").split.nunique().eq(1).all()
    # pandas outer merge can sort keys. Cache follows original manifest order.
    order=pd.read_csv(sim/"data.csv",usecols=["instance_id"]).instance_id
    data=data.set_index("instance_id").loc[order].reset_index()
    x=np.load(res/"frames_96_20_300.npy",mmap_mode="r")
    f=data[FIELDS].to_numpy().copy()
    for j in (1,3,6): f[:,j]=np.log1p(f[:,j])
    tr=data.split.eq("train"); mu=f[tr].mean(0); sd=f[tr].std(0); sd[sd==0]=1
    return data,x,torch.from_numpy(((f-mu)/sd).astype("float32"))
def go(root,out,smoke):
    out.mkdir(exist_ok=True,parents=True); torch.set_num_threads(4)
    data,x,f=inputs(root); res=root/"results1";sim=root/"simulation_output1"
    flat=data.frame_files.str.split(";").explode()
    assert flat.is_unique and len(flat)==len(data)*5 and x.shape==(len(data),5,96,96)
    manifest=pd.read_csv(sim/"frames.csv")
    assert set(manifest.file)==set(flat) and len(manifest)==len(flat)
    assert all(manifest.set_index("file").loc[flat,"instance_id"].values==np.repeat(data.instance_id.values,5))
    y=data.se_diopters.values; test=np.flatnonzero(data.split.eq("test"))
    pred=pd.read_csv(res/"fusion_test_predictions.csv").set_index("instance_id").loc[data.instance_id.iloc[test]]
    assert np.allclose(pred.se_true,y[test])
    model=Fusion(res/"best_fusion_F7.keras").requires_grad_(False)
    indices=test[:3] if smoke else np.arange(len(data))
    feats=[]; pixels=[]; elapsed=[]; exact=set(); cross=set(); seen={}
    start=time.perf_counter()
    for i in indices:
        # Check every cache row against the independently decoded source sequence.
        imgs=[]
        for j,name in enumerate(data.frame_files.iloc[i].split(";")):
            raw=cv2.imread(str(sim/name),0)
            crop=cv2.resize(raw[20:300,20:300],(96,96),interpolation=cv2.INTER_AREA)
            assert np.array_equal(x[i,j],crop), (i,j,name)
            h=hashlib.sha256(crop.tobytes()).digest()
            if h in seen and seen[h]!=data.split.iat[i]: cross.add(h)
            seen[h]=data.split.iat[i]
            imgs.append(cv2.resize(raw,(16,16),interpolation=cv2.INTER_AREA))
        pixels.append(np.mean(imgs,0).ravel()/255)
    with torch.inference_mode():
        for batch in np.array_split(indices,max(1,int(np.ceil(len(indices)/8)))):
            a=torch.tensor(x[batch],dtype=torch.float32)/255
            tick=time.perf_counter()
            feats.append(model.embedding(a,f[batch]).numpy())
            elapsed.append(time.perf_counter()-tick)
        emb=np.concatenate(feats); yp=model.output(torch.from_numpy(emb)).flatten().numpy()*model.scale+model.offset
    diff=max(abs((yp if smoke else yp[test])-pred.se_pred_fusion_F7.values[:3 if smoke else None]))
    print("Replay max difference",diff,"elapsed",time.perf_counter()-start,flush=True)
    assert diff<.001,"Checkpoint/cache/scaler mismatch"
    if smoke:return
    np.savez(out/"private_cache.npz",embedding=emb,pixels=np.array(pixels,dtype="float32"))
    audit=dict(max_difference_D=float(diff),sequence_count=len(data),frames=len(flat),base_images=data.base_image.nunique(),
               grounding_rows=len(pd.read_csv(root/"GROUNDED_DATA.csv")),distinct_cached_frames=len(seen),cross_split_frame_hashes=len(cross),
               working_distance_values=data.working_distance_mm_mean.unique().tolist(),replay_seconds=time.perf_counter()-start,
               embedding_seconds=sum(elapsed),cpu=platform.processor(),torch=torch.__version__,
               hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [sim/"data.csv",sim/"frames.csv",res/"splits.csv",res/"best_fusion_F7.keras",res/"fusion_test_predictions.csv"]})
    (out/"audit.json").write_text(json.dumps(audit,indent=2))
    data[["instance_id","base_image","split"]].to_csv(out/"splits.csv",index=False)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("--out",type=Path,default=Path("outputs"));p.add_argument("--smoke",action="store_true");a=p.parse_args();go(a.root,a.out,a.smoke)
