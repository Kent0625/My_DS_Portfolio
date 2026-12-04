"""Compare initial weights on the E-Eye Part 3 train/validation split. Pass the dataset folder."""
import sys
from pathlib import Path
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn

def run(root):
    torch.set_num_threads(2)
    sim = root / "simulation_output1"
    df = pd.read_csv(sim / "data.csv").merge(pd.read_csv(root / "results1/splits.csv")[["instance_id","split"]],
                                             on="instance_id", validate="one_to_one")
    assert df.groupby("base_image").split.nunique().max() == 1
    df = df[df.split.isin(["train","val"])].reset_index(drop=True)
    tr, va = [torch.from_numpy(np.flatnonzero(df.split.eq(k))) for k in ("train","val")]
    assert (len(tr), len(va)) == (2138, 446)
    images = []
    for names in df.frame_files:
        frames = [cv2.resize(cv2.imread(str(sim / n), 0), (16,16), interpolation=cv2.INTER_AREA)
                  for n in names.split(";")]
        assert len(frames) == 5
        images.append(np.mean(frames, axis=0).ravel() / 255)
    img = torch.tensor(np.stack(images), dtype=torch.float32)
    cols = ["working_distance_mm_mean","pupil_diameter_mm_mean","pupil_diameter_mm_var","brightness_mean","brightness_var"]
    f = torch.tensor(df[cols].values, dtype=torch.float32)
    f = (f-f[tr].mean(0))/f[tr].std(0).clamp_min(1e-6)
    y = torch.tensor(df.se_diopters.values, dtype=torch.float32)
    rows = []
    for seed in (7,19,43):
        for method in ("He","Xavier","Hand-designed"):
            torch.manual_seed(seed)
            spatial = nn.Linear(256,1,bias=False)
            head = nn.Sequential(nn.Linear(6,32),nn.ReLU(),nn.Linear(32,1))
            with torch.no_grad():
                if method == "He":
                    nn.init.kaiming_normal_(spatial.weight, nonlinearity="relu")
                elif method == "Xavier":
                    nn.init.xavier_normal_(spatial.weight)
                else:
                    spatial.weight.fill_(1/16)
                    spatial.weight[:, :128] = -1/16
            opt = torch.optim.Adam([*spatial.parameters(), *head.parameters()], lr=.001)
            gen = torch.Generator().manual_seed(seed)
            def predict(idx):
                return head(torch.cat([f[idx], spatial(img[idx])], dim=1)).flatten()
            for epoch in range(11):
                if epoch:
                    for idx in tr[torch.randperm(len(tr), generator=gen)].split(32):
                        opt.zero_grad()
                        (predict(idx)-y[idx]).abs().mean().backward()
                        opt.step()
                with torch.no_grad():
                    err = (predict(va)-y[va]).abs()
                    rows.append((method, seed, epoch, float(100*(err<=.5).float().mean()), float(err.mean())))
    scores = pd.DataFrame(rows, columns=["method","seed","epoch","within_half_pct","mae_D"])
    scores.to_csv("eeye_epochs.csv", index=False)
    fig, axes = plt.subplots(1,2,figsize=(9,3.8),layout="constrained")
    for name, group in scores.groupby("method",sort=False):
        for ax,col,label in zip(axes, ["within_half_pct","mae_D"],["Within 0.50 D (%)","Mean absolute error (D)"]):
            stats=group.groupby("epoch")[col].agg(["mean","std"])
            ax.plot(stats.index,stats["mean"],marker=".",label=name)
            ax.fill_between(stats.index,stats["mean"]-stats["std"],stats["mean"]+stats["std"],alpha=.12)
            ax.set(xlabel="Training epoch",ylabel=label,xticks=[0,2,4,6,8,10])
    axes[1].legend()
    fig.savefig("eeye-epochs.svg")
    print(scores[scores.epoch.isin([0,10])].groupby(["method","epoch"])[["within_half_pct","mae_D"]].agg(["mean","std"]))

if __name__ == "__main__":
    run(Path(sys.argv[1]))
