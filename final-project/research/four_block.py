"""Capstone-style architecture sensitivity study. The source Keras graph is unavailable."""

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from data import load_corpus
from model import initial_filter
from run import metrics, latency


class FourBlock(nn.Module):
    def __init__(self, method, seed, mean, scale):
        super().__init__()
        torch.manual_seed(seed)
        self.register_buffer("mean", mean)
        self.register_buffer("scale", scale)
        blocks = []
        channels = 1
        for width in (32, 64, 128, 128):
            blocks.extend(
                [
                    nn.Conv2d(channels, width, 3, padding=1),
                    nn.BatchNorm2d(width),
                    nn.ReLU(),
                    nn.MaxPool2d(2),
                ]
            )
            channels = width
        self.encoder = nn.Sequential(*blocks, nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.structured = nn.Sequential(
            nn.Linear(5, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU()
        )
        self.register_buffer(
            "filter", None if method == "fusion5" else initial_filter(method, seed)
        )
        self.head = nn.Sequential(
            nn.Linear(160 + int(self.filter is not None), 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x, f):
        n, t = x.shape[:2]
        inputs = [
            self.encoder(x.flatten(0, 1)).reshape(n, t, 128).mean(1),
            self.structured((f - self.mean) / self.scale),
        ]
        if self.filter is not None:
            inputs.append((x.mean(1).flatten(1) @ self.filter).unsqueeze(1))
        return self.head(torch.cat(inputs, 1)).flatten()


def run(args):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    d = load_corpus(args.root, args.corpus, args.slope_columns)
    x, f, y = d.frames, d.features[:, :5], d.target
    tr, va, te = [
        torch.from_numpy(np.flatnonzero(d.split == s)) for s in ("train", "val", "test")
    ]
    out = args.out
    out.mkdir(exist_ok=False, parents=True)
    rows, history, predictions = [], [], []
    cfg = dict(
        epochs=1 if args.smoke else 34,
        batch=16,
        patience=6,
        lr=0.001,
        seeds=[7] if args.smoke else [7, 19, 43, 59, 83],
        loss="MAE",
        optimizer="Adam",
    )
    (out / "config.json").write_text(
        json.dumps(
            dict(
                **cfg,
                fingerprint=d.fingerprint,
                train=tr.tolist(),
                validation=va.tolist(),
                test=te.tolist(),
            ),
            indent=1,
        )
        + "\n"
    )
    for seed in cfg["seeds"]:
        for method in ("fusion5", "random_fixed", "program_fixed"):
            key = dict(method=method, seed=seed)
            scale = f[tr].std(0, unbiased=False)
            model = FourBlock(
                method, seed, f[tr].mean(0), torch.where(scale > 1e-7, scale, 1.0)
            )
            opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
            rng = torch.Generator().manual_seed(seed)
            best, selected, best_loss = None, 0, float("inf")
            start = time.perf_counter()
            for epoch in range(cfg["epochs"] + 1):
                if epoch:
                    model.train()
                    for batch in tr[torch.randperm(len(tr), generator=rng)].split(
                        cfg["batch"]
                    ):
                        opt.zero_grad()
                        (model(x[batch], f[batch]) - y[batch]).abs().mean().backward()
                        opt.step()
                model.eval()
                with torch.no_grad():
                    losses = [
                        (model(x[j], f[j]) - y[j]).abs().mean().item() for j in (tr, va)
                    ]
                history.append(
                    {
                        **key,
                        "epoch": epoch,
                        "train_mae": losses[0],
                        "val_mae": losses[1],
                    }
                )
                if losses[1] < best_loss:
                    best_loss, selected, best = (
                        losses[1],
                        epoch,
                        copy.deepcopy(model.state_dict()),
                    )
                elif epoch - selected >= cfg["patience"]:
                    break
            model.load_state_dict(best)
            seconds = time.perf_counter() - start
            with torch.inference_mode():
                pred = model(x[te], f[te]).numpy()
                im, feat = x[te[:1]], f[te[:1]]
                ms = latency(lambda: model(im, feat))
            n_params = sum(p.numel() for p in model.parameters())
            rows.append(
                {
                    **key,
                    **metrics(y[te].numpy(), pred),
                    "selected_epoch": selected,
                    "train_s": seconds,
                    "inference_ms": ms,
                    "trainable": n_params,
                    "parameters": n_params + (256 if model.filter is not None else 0),
                }
            )
            predictions.extend(
                dict(
                    **key,
                    row=i.item(),
                    group=d.group[i],
                    target=y[i].item(),
                    prediction=p,
                )
                for i, p in zip(te, pred)
            )
            print(seed, method, round(seconds, 2), flush=True)
    for name, values in [
        ("runs", rows),
        ("epochs", history),
        ("predictions", predictions),
    ]:
        pd.DataFrame(values).to_csv(out / (name + ".csv"), index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--corpus", choices=["companion", "part3"], default="companion")
    ap.add_argument("--slope-columns", nargs=2, default=[])
    run(ap.parse_args())
