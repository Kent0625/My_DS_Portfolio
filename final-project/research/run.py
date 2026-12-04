"""Train on a local, read-only input tree. Every run writes to a fresh directory."""

import argparse
import copy
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFilter
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from data import descriptors, load_corpus, partitions
from model import Regressor

HERE = Path(__file__).resolve().parent


def metrics(y, p):
    e = np.asarray(p, dtype=float) - np.asarray(y, dtype=float)
    a = np.abs(e)
    return dict(
        mae=a.mean(),
        rmse=np.sqrt(np.mean(e**2)),
        median_ae=np.median(a),
        bias=e.mean(),
        r2=r2_score(y, p) if np.ptp(y) else float("nan"),
        within025=100 * np.mean(a <= 0.25),
        within050=100 * np.mean(a <= 0.5),
        within100=100 * np.mean(a <= 1),
    )


def challenges(root):
    """Perturb native 160 px crops before downsampling and re-extract all descriptors."""
    source = root / "hybrid_data"
    rng = np.random.default_rng(908)
    views = {}
    for path in pd.read_csv(source / "metadata.csv").path:
        with Image.open(source / path) as image:
            raw = np.asarray(image.convert("L")).astype(float)
            arrays = dict(
                gain_down=raw * 0.9,
                gain_up=raw * 1.1,
                offset=raw + 5,
                read_noise=raw + rng.normal(0, 0.6, raw.shape),
                blur=np.asarray(image.filter(ImageFilter.GaussianBlur(1))),
                shift=np.pad(raw, ((0, 0), (2, 0)), mode="edge")[:, :-2],
            )
            for key, value in arrays.items():
                im = Image.fromarray(np.uint8(np.clip(value.round(), 0, 255)))
                views.setdefault(key, []).append(
                    np.asarray(im.resize((16, 16), Image.Resampling.BOX))
                )
    result = {}
    for key, value in views.items():
        x = torch.tensor(np.array(value), dtype=torch.float32)[:, None, None] / 255
        result[key] = x, descriptors(x)
    return result


def train(data, tr, va, method, seed, cfg):
    x, f, y = data.frames, data.features, data.target
    scale = f[tr].std(0, unbiased=False)
    model = Regressor(
        method, seed, f[tr].mean(0), torch.where(scale > 1e-7, scale, 1.0)
    )
    return fit_model(model, x, f, y, tr, va, seed, cfg)


def fit_model(model, x, f, y, tr, va, seed, cfg, steps_per_check=None):
    """Select the checkpoint on validation groups, with an epoch or fixed-step budget."""
    tr = torch.as_tensor(tr)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    batch_rng = torch.Generator().manual_seed(seed)
    best, best_loss, selected = None, float("inf"), 0
    history = []
    for epoch in range(cfg["epochs"] + 1):
        if epoch:
            model.train()
            if steps_per_check is None:
                order = torch.randperm(len(tr), generator=batch_rng)
                batches = tr[order].split(cfg["batch_size"])
            else:
                draws = torch.randint(
                    len(tr), (steps_per_check, cfg["batch_size"]), generator=batch_rng
                )
                batches = tr[draws]
            for ids in batches:
                opt.zero_grad()
                loss = (model(x[ids], f[ids]) - y[ids]).abs().mean()
                loss.backward()
                opt.step()
        model.eval()
        with torch.no_grad():
            losses = [
                (model(x[idx], f[idx]) - y[idx]).abs().mean().item() for idx in (tr, va)
            ]
        history.append(dict(epoch=epoch, train_mae=losses[0], val_mae=losses[1]))
        if losses[1] < best_loss:
            selected, best_loss = epoch, losses[1]
            best = copy.deepcopy(model.state_dict())
        elif epoch - selected >= cfg["patience"]:
            break
    model.load_state_dict(best)
    return model.eval(), history, selected


def latency(predict):
    for _ in range(5):
        predict()
    times = []
    for _ in range(25):
        start = time.perf_counter_ns()
        predict()
        times.append((time.perf_counter_ns() - start) / 1e6)
    return float(np.median(times))


def run(args):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg = json.loads(args.config.read_text())
    if args.smoke:
        cfg.update(seeds=[7], epochs=1)
    d = load_corpus(args.root, args.corpus, args.slope_columns, args.participant_map)
    if args.corpus == "part3" and not args.slope_columns:
        cfg["core"] = [method for method in cfg["core"] if method != "fusion7"]
    perturb = (
        challenges(args.root) if args.corpus == "companion" and not args.smoke else {}
    )
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = dict(
        corpus=args.corpus,
        fingerprint=d.fingerprint,
        config=cfg,
        smoke=args.smoke,
        torch=torch.__version__,
        python=platform.python_version(),
        machine=platform.machine(),
        slope_columns=args.slope_columns,
        grouping="participant"
        if args.corpus == "companion" or args.participant_map
        else "base_image",
        splits={},
    )
    predictions, histories, runs, robust = [], [], [], []
    folds = list(partitions(d, cfg)) + list(partitions(d, cfg, size=True))
    if args.smoke:
        folds = folds[:1]
    for fold, tr, va, te in folds:
        sets = [set(d.group[idx]) for idx in (tr, va, te)]
        if any(sets[i] & sets[j] for i, j in ((0, 1), (0, 2), (1, 2))):
            raise ValueError("Overlapping evaluation groups")
        manifest["splits"][fold] = dict(
            train=tr.tolist(), validation=va.tolist(), test=te.tolist()
        )
        core = fold.startswith("outer")
        for method in cfg["core"] if core else cfg["size_models"]:
            for seed in cfg["seeds"][:1] if method == "ridge" else cfg["seeds"]:
                key = dict(fold=fold, method=method, seed=seed)
                start = time.perf_counter()
                if method == "ridge":
                    ridge = make_pipeline(
                        StandardScaler(), Ridge(alpha=cfg["ridge_alpha"])
                    )
                    ridge.fit(d.features[tr, :5].numpy(), d.target[tr].numpy())
                    seconds = time.perf_counter() - start
                    pred = ridge.predict(d.features[te, :5].numpy())
                    sample = d.features[te[:1], :5].numpy()
                    ms = latency(lambda: ridge.predict(sample))
                    count = trainable = 6
                    selected = 0
                else:
                    net, history, selected = train(d, tr, va, method, seed, cfg)
                    seconds = time.perf_counter() - start
                    histories.extend({**key, **h} for h in history)
                    count = sum(p.numel() for p in net.parameters())
                    trainable = sum(
                        p.numel() for p in net.parameters() if p.requires_grad
                    )
                    with torch.inference_mode():
                        pred = net(d.frames[te], d.features[te]).numpy()
                        sample = (d.frames[te[:1]], d.features[te[:1]])
                        ms = latency(lambda: net(*sample))
                        if core and method in cfg["size_models"]:
                            for condition, (im, features) in perturb.items():
                                value = net(im[te], features[te]).numpy()
                                robust.append(
                                    {
                                        **key,
                                        "condition": condition,
                                        **metrics(d.target[te].numpy(), value),
                                    }
                                )
                        if (
                            fold == "outer00"
                            and method == "program_fixed"
                            and seed == cfg["seeds"][0]
                        ):
                            # Serialize an inference graph with preprocessing buffers, using shape-only inputs.
                            graph = torch.jit.trace(
                                net, tuple(torch.zeros_like(v) for v in sample)
                            )
                            path = args.output / "fusion_cpu.pt"
                            graph.save(str(path))
                            loaded = torch.jit.load(str(path)).eval()
                            diff = (
                                (
                                    loaded(d.frames[te], d.features[te])
                                    - torch.tensor(pred)
                                )
                                .abs()
                                .max()
                                .item()
                            )
                            if diff > 1e-5:
                                raise ValueError("Export parity failed")
                            manifest["export"] = dict(
                                bytes=path.stat().st_size,
                                max_abs_diff=diff,
                                eager_ms=ms,
                                jit_ms=latency(lambda: loaded(*sample)),
                                **key,
                            )
                runs.append(
                    {
                        **key,
                        **metrics(d.target[te].numpy(), pred),
                        "n_train": len(tr),
                        "n_groups": len(sets[0]),
                        "n_test": len(te),
                        "parameters": count,
                        "trainable": trainable,
                        "selected_epoch": selected,
                        "train_s": seconds,
                        "inference_ms": ms,
                    }
                )
                predictions.extend(
                    dict(
                        **key,
                        row=i,
                        group=d.group[i],
                        base=d.base[i],
                        target=d.target[i].item(),
                        prediction=v,
                        brightness=d.frames[i].mean().item(),
                    )
                    for i, v in zip(te, pred)
                )
        print("Completed", fold, flush=True)
    for name, rows in [
        ("runs.csv", runs),
        ("epochs.csv.gz", histories),
        ("predictions.csv.gz", predictions),
        ("robustness.csv", robust),
    ]:
        if rows:
            pd.DataFrame(rows).to_csv(args.output / name, index=False)
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, separators=(",", ":")) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    parser.add_argument("--corpus", choices=["part3", "companion"], default="companion")
    parser.add_argument("--slope-columns", nargs=2, default=[])
    parser.add_argument(
        "--participant-map",
        type=Path,
        help="Local Part 3 CSV with base_image and group_id",
    )
    parser.add_argument("--smoke", action="store_true")
    run(parser.parse_args())
