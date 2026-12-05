"""Paired, equal-base summaries and descriptive ensemble diagnostics from saved predictions."""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest, spearmanr
from experiments import CFG
from verify import metrics

def main(out):
    tables=[]
    for name,file in [("ridge","grouped.csv"),("frozen_random_encoder","grouped_fusion.csv")]:
        df=pd.read_csv(out/file).query("fraction==1")
        if "axis" in df:df=df[df.axis=="sequences"]
        assert df.held.nunique()==14 and df.groupby(["held","method"]).seed.nunique().eq(3).all()
        for metric in ("mae","within_50","rmse","bias"):
            mat=df.pivot_table(index="held",columns="method",values=metric,aggfunc="mean")
            for control in ["none","matched"]:
                delta=mat.programmed-mat[control]
                rng=np.random.default_rng(CFG["bootstrap_seed"])
                ci=np.quantile(rng.choice(delta,(CFG["bootstrap_draws"],len(delta))).mean(1),[.025,.975])
                d=delta[delta.abs()>1.e-8]
                tables.append(dict(design=name,metric=metric,comparison="programmed minus "+control,
                    bases=len(delta),difference=delta.mean(),fold_sd=delta.std(),ci025=ci[0],ci975=ci[1],
                    negative=(d<0).sum(),ties=len(delta)-len(d),
                    sign_p=binomtest(int((d<0).sum()),len(d)).pvalue if len(d) else 1))
        columns=["mae","rmse","median_ae","r2","bias","within_25","within_50","within_100"]
        means=df.groupby(["method","held"])[columns].mean()
        out_table=means.groupby("method").mean().add_suffix("_mean").join(means.groupby("method").std().add_suffix("_fold_sd"))
        out_table=out_table.join(df.groupby(["method","held"])[columns].std().groupby("method").mean().add_suffix("_mean_seed_sd"))
        out_table.to_csv(out/(name+"_summary.csv"))
    pd.DataFrame(tables).to_csv(out/"paired.csv",index=False)
    preds=pd.read_csv(out/"ten/pilot_predictions.csv")
    results=[]
    for method,part in preds.groupby("method"):
        values=part.pivot(index=["instance_id","target"],columns="seed",values="prediction")
        assert len(values)==416 and len(values.columns)==3
        y=values.index.get_level_values("target").to_numpy()
        p=values.mean(1).values;s=values.std(1).values
        results.append(dict(method=method,mean_disagreement_D=s.mean(),rank_corr_abs_error=spearmanr(s,abs(p-y)).statistic,**metrics(y,p)))
    pd.DataFrame(results).to_csv(out/"ensemble.csv",index=False)

if __name__=="__main__":main(Path(sys.argv[1]))
