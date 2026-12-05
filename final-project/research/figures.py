"""Render the figures from the published numerical bundle, without private inputs."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

COLORS=["#006b65","#ce5c23","#3756a4","#80588b","#747a32","#873b54"]
NAMES={"none":"No branch","matched":"Matched random","programmed":"Programmed","he":"He","xavier":"Xavier",
       "matched_train":"Random · train","matched_fixed":"Random · fixed","written_train":"Programmed · train","written_fixed":"Programmed · fixed"}
def main(out,dest):
    dest.mkdir(exist_ok=True,parents=True)
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,"svg.fonttype":"none",
                         "axes.prop_cycle":plt.cycler(color=COLORS),"svg.hashsalt":"eeye"})
    def save(fig,name):
        fig.savefig(dest/(name+".svg"),bbox_inches="tight",metadata={"Date":None});plt.close(fig)
    def panels(a,b,size):
        return plt.subplots(a,b,figsize=size,layout="constrained",squeeze=False)
    def box(ax,y,txt):
        ax.text(.5,y,txt,ha="center",va="center",transform=ax.transAxes,
                bbox=dict(boxstyle="round,pad=.45",fc="#eff7f5",ec="#397d78"))
    def flow(ax,labels):
        ax.axis("off")
        ys=np.linspace(.89,.09,len(labels))
        for i,(y,label) in enumerate(zip(ys,labels)):
            box(ax,y,label)
            if i<len(labels)-1:ax.annotate("",xy=(.5,ys[i+1]+.075),xytext=(.5,y-.08),xycoords="axes fraction",arrowprops=dict(arrowstyle="->",color="#397d78"))
    fig,axes=panels(1,3,(13,4.7));a,b,c=axes[0]
    flow(a,["14 source textures + 59 grounding rows","Simulator assigns D and renders a crescent","3,000 sequences × 5 frames","Group by base before fitting or scoring"])
    flow(b,["5 grayscale crops · 96 × 96 each","Shared CNN · 32 → 64 → 128 → 128","Spatial + temporal mean → image FC64","Join structured MLP32 → FC128 → FC64","Linear SE estimate in diopters"])
    k=np.ones((16,16));k[:8]=-1
    c.imshow(k,cmap=ListedColormap(["#394f86","#e0a54b"]),vmin=-1,vmax=1)
    c.text(7.5,3.5,"−1/16",ha="center",color="white",size=17);c.text(7.5,11.5,"+1/16",ha="center",size=17)
    c.set(xticks=[],yticks=[],xlabel="16 × 16 · unit Euclidean norm")
    for ax,t in zip([a,b,c],["Data and evaluation","Part 3 fusion network","Programmed projection"]):ax.set_title(t)
    save(fig,"design")

    hist=pd.read_csv(out/"historical.csv").set_index("method")
    labels=["Ridge F5","CNN","MLP F5","MLP F7","Fusion F5","Fusion F7"]
    sel=hist.loc[["ridge_F5","se_pred_cnn","se_pred_mlp_F5","se_pred_mlp_F7","se_pred_fusion_F5","se_pred_fusion_F7"]]
    fig,axes=panels(1,2,(10,3.6))
    for ax,col,title in zip(axes[0],["mae","within_50"],["Mean absolute error (D)","Within 0.50 D (%)"]):
        ax.barh(labels,sel[col],color=COLORS);ax.invert_yaxis();ax.set_xlabel(title)
    save(fig,"models")
    ep=pd.read_csv(out/"ten/pilot_epochs.csv")
    fig,axes=panels(1,3,(13,4.2))
    for method,part in ep.groupby("method"):
        for ax,col,title in zip(axes[0],["train_mae","mae","within_50"],["Training MAE (D)","Validation MAE (D)","Validation within 0.50 D (%)"]):
            agg=part.groupby("epoch")[col].agg(["mean","std"]).dropna()
            line=ax.plot(agg.index,agg["mean"],label=NAMES[method],lw=1.6)[0]
            ax.fill_between(agg.index,agg["mean"]-agg["std"],agg["mean"]+agg["std"],color=line.get_color(),alpha=.08)
            ax.set(xlabel="Epoch",ylabel=title,xticks=[0,2,4,6,8,10])
    axes[0,2].legend(fontsize=8,loc="best");save(fig,"epochs")
    ridge=pd.read_csv(out/"grouped.csv");fusion=pd.read_csv(out/"grouped_fusion.csv")
    fig,axes=panels(1,2,(11,4))
    for ax,df,title in zip(axes[0],[ridge.query("axis=='sequences'"),fusion],["F5 ridge","F7 fusion with fixed random encoder"]):
        tbl=df.query("fraction==1").pivot_table(index="held",columns="method",values="mae")
        tbl=tbl.loc[sorted(tbl.index,key=lambda x:int(x.split(".")[0]))]
        for method in ["none","matched","programmed"]:ax.plot(range(len(tbl)),tbl[method],marker=".",label=NAMES[method])
        ax.set(title=title,xlabel="Held-out base ID",ylabel="MAE (D)",xticks=range(len(tbl)),xticklabels=[s.split(".")[0] for s in tbl.index])
        ax.legend(fontsize=8)
    save(fig,"folds")
    fig,axes=panels(1,3,(13,4))
    for ax,df,title in zip(axes[0],[ridge[ridge.axis=="sequences"],ridge[ridge.axis=="bases"],fusion[fusion.held.isin(fusion.loc[fusion.fraction<1,"held"])]],
        ["Ridge · sequence fraction","Ridge · base fraction","Fixed-encoder fusion · sequence fraction"]):
        for method,part in df.groupby("method"):
            fold=part.groupby(["fraction","held"]).mae.mean()
            a=fold.groupby("fraction").agg(["mean","std"]);line=ax.plot(a.index*100,a["mean"],".-",label=NAMES[method])[0]
            ax.fill_between(a.index*100,a["mean"]-a["std"],a["mean"]+a["std"],alpha=.10,color=line.get_color())
        ax.set(xlabel="Available training data (%)",ylabel="MAE (D)",title=title);ax.legend(fontsize=8)
    save(fig,"size")
    p=pd.read_csv(out/"predictions.csv").query("method=='continued' and seed==7")
    fig,axes=panels(2,2,(11,7))
    a,b,c,d=axes.ravel()
    for g,part in p.groupby("base_image"):a.scatter(part.target,part.prediction,s=7,alpha=.45,label=g)
    limits=[p.target.min(),p.target.max()];a.plot(limits,limits,color="gray",ls="--");a.set(xlabel="Simulated SE (D)",ylabel="Predicted SE (D)");a.legend()
    b.hist(p.prediction-p.target,bins=26,color=COLORS[0]);b.axvline(0,color="black",lw=1);b.set(xlabel="Predicted − target (D)",ylabel="Sequences")
    stress=pd.read_csv(out/"stress.csv");c.barh(["Original","Gain ×0.85","Gain ×1.15","Noise 0.9 DN","Shift 3 px","Blur σ=1 px"],stress.mae,color=COLORS[2]);c.set_xlabel("MAE (D)")
    sub=pd.read_csv(out/"subgroups.csv").query("field=='target_D'")
    d.barh([f"{g}   n={n}" for g,n in zip(sub.group,sub.n)],sub.mae,color=COLORS[1]);d.set(xlabel="MAE (D)",ylabel="Target interval (D)")
    save(fig,"diagnostics")
    perf=pd.read_csv(out/"historical_runtime.csv")
    fig,axes=panels(1,1,(7.8,4));ax=axes.item()
    for i,row in perf.iterrows():
        ax.scatter(row["ms/instance"],row.test_MAE,s=50)
        ax.annotate(row.label,(row["ms/instance"],row.test_MAE),xytext=(6,6 if i!=4 else -12),textcoords="offset points")
    ax.set(xscale="log",xlabel="Archived inference time per sequence (ms, log scale)",ylabel="Archived test MAE (D)",ylim=(.05,1.65));ax.margins(x=.22)
    save(fig,"efficiency")

if __name__=="__main__":main(Path(sys.argv[1]),Path(sys.argv[2]))
