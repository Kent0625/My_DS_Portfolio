"""Paired ImageNet transfer pilot on the companion's fixed participant split."""

import argparse
import copy
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights

from run import metrics, latency


def run(root, out, smoke):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    df = pd.read_csv(root / "hybrid_data/metadata.csv")
    assert df.groupby("subject_id").split.nunique().max() == 1
    rows = []
    for path in df.path:
        with Image.open(root / "hybrid_data" / path) as im:
            rows.append(
                np.array(im.convert("L").resize((64, 64), Image.Resampling.BOX))
            )
    x = torch.tensor(np.stack(rows)).float()[:, None] / 255
    x = (x - torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]) / torch.tensor(
        [0.229, 0.224, 0.225]
    )[None, :, None, None]
    y = torch.tensor(df.diopter.values, dtype=torch.float32)
    tr, va, te = [
        torch.from_numpy(np.flatnonzero(df.split == k))
        for k in ("train", "val", "test")
    ]
    encoder = mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V2).features.eval()
    start = time.perf_counter()
    with torch.no_grad():
        cache = torch.cat([encoder[:-1](part) for part in x.split(32)])
    prep = time.perf_counter() - start
    scores, histories, predictions = [], [], []
    for seed in [7] if smoke else [7, 19, 43]:
        for tune in [False, True]:
            torch.manual_seed(seed)
            tail = copy.deepcopy(encoder[-1]).requires_grad_(tune)
            # Fixed BN running moments for both protocols, including the final projection.
            readout = nn.Sequential(
                tail, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(1280, 1)
            ).eval()
            opt = torch.optim.Adam(
                [p for p in readout.parameters() if p.requires_grad], lr=0.001
            )
            rng = torch.Generator().manual_seed(seed)
            best_loss, best, selected = float("inf"), None, 0
            key = dict(seed=seed, method="tuned_last" if tune else "frozen")
            start = time.perf_counter()
            for epoch in range(2 if smoke else 19):
                if epoch:
                    for idx in tr[torch.randperm(len(tr), generator=rng)].split(64):
                        opt.zero_grad()
                        (readout(cache[idx]).flatten() - y[idx]).abs().mean().backward()
                        opt.step()
                with torch.no_grad():
                    val = (readout(cache[va]).flatten() - y[va]).abs().mean().item()
                histories.append({**key, "epoch": epoch, "val_mae": val})
                if val < best_loss:
                    best_loss, best, selected = (
                        val,
                        copy.deepcopy(readout.state_dict()),
                        epoch,
                    )
                elif epoch - selected >= 5:
                    break
            readout.load_state_dict(best)
            seconds = time.perf_counter() - start
            with torch.inference_mode():
                pred = readout(cache[te]).flatten().numpy()
                full = nn.Sequential(encoder[:-1], readout).eval()
                sample = x[te[:1]]
                ms = latency(lambda: full(sample))
            scores.append(
                {
                    **key,
                    **metrics(y[te].numpy(), pred),
                    "selected_epoch": selected,
                    "head_train_s": seconds,
                    "shared_cache_s": prep,
                    "inference_ms": ms,
                    "parameters": sum(p.numel() for p in full.parameters()),
                    "trainable": sum(
                        p.numel() for p in readout.parameters() if p.requires_grad
                    ),
                }
            )
            predictions.extend(
                dict(**key, row=i.item(), target=y[i].item(), prediction=p)
                for i, p in zip(te, pred)
            )
    out.mkdir(parents=True, exist_ok=False)
    for filename, values in [
        ("scores", scores),
        ("history", histories),
        ("predictions", predictions),
    ]:
        pd.DataFrame(values).to_csv(out / (filename + ".csv"), index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    run(args.root, args.out, args.smoke)
