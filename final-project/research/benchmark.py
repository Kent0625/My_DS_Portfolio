"""Benchmark the saved F7 CNN–MLP on five already-prepared frames per sequence."""
import json, platform, sys, time
from pathlib import Path
import numpy as np
import torch
from verify import Fusion, inputs, metrics

def main(root,out):
    torch.set_num_threads(4)
    d,x,f=inputs(root);te=np.flatnonzero(d.split=="test");y=d.se_diopters.to_numpy()[te]
    model=Fusion(root/"results1/best_fusion_F7.keras").eval()
    a=torch.from_numpy(np.array(x[te])).float()/255;b=f[te]
    with torch.inference_mode():
        traced=torch.jit.trace(model,(a[:1],b[:1]))
        path=out/"private_fusion.ts";traced.save(str(path));loaded=torch.jit.load(str(path)).eval()
        results={};reference=None
        for name,m in [("eager",model),("torchscript",loaded)]:
            p=torch.cat([m(a[i:i+8],b[i:i+8]) for i in range(0,len(te),8)]).numpy()
            if reference is None:reference=p
            for i in range(10):m(a[i:i+1],b[i:i+1])
            times=[]
            for i in range(60):
                t=time.perf_counter_ns();m(a[i:i+1],b[i:i+1]);times.append((time.perf_counter_ns()-t)*1e-6)
            results[name]=dict(median_ms=float(np.median(times)),p95_ms=float(np.percentile(times,95)),n=60,
                max_difference_D=float(np.max(abs(reference-p))),**metrics(y,p))
        assert results["torchscript"]["max_difference_D"]<.001
        results.update(bytes=path.stat().st_size,cpu=platform.processor(),threads=4,torch=torch.__version__)
        (out/"benchmark.json").write_text(json.dumps(results,indent=2))
if __name__=="__main__":main(Path(sys.argv[1]),Path(sys.argv[2]))
