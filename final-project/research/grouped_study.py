"""Leave one person out on the pinned companion corpus. Each fold is reproducible alone."""

import argparse
import concurrent.futures
import hashlib
import json
import math
import multiprocessing
import os
import platform
import tempfile
import time
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from data import descriptors, load_corpus, partitions
from four_block import FourBlock
from model import Regressor
from run import HERE, fit_model, latency, metrics


def sizes(train, corpus, config, fold_number):
    rng = np.random.default_rng([config["subset_seed"], fold_number])
    people = rng.permutation(np.unique(corpus.group[train]))
    bases = [
        rng.permutation(train[corpus.base[train] == b])
        for b in np.unique(corpus.base[train])
    ]
    for fraction in config["fractions"]:
        if fraction == 1:
            yield "full100", train
            continue
        percent = round(100 * fraction)
        selected = [b[: max(1, round(len(b) * fraction))] for b in bases]
        yield f"rows{percent:02d}", np.sort(np.concatenate(selected))
        chosen = people[: max(1, round(len(people) * fraction))]
        yield f"groups{percent:02d}", train[np.isin(corpus.group[train], chosen)]


def exterior_corpus(root, data, config):
    source = root / "hybrid_data"
    meta = pd.read_csv(source / "metadata.csv")
    radii = meta.pupil_radius_px.unique()
    if len(radii) != 1 or not np.isfinite(radii[0]) or radii[0] <= 0:
        raise ValueError("Exterior control requires one fixed output-space aperture")
    # The same mask is applied across all targets and participants.
    radius = config["renderer_support_in_pupil_radii"] * radii[0] + 1
    frames = []
    for row in meta.itertuples():
        with Image.open(source / row.path) as image:
            pixels = np.array(image.convert("L"))
        h, w = pixels.shape
        yy, xx = np.ogrid[:h, :w]
        # Metadata radius is rounded to two decimals. Add a native pixel beyond support.
        aperture = (yy - (h - 1) / 2) ** 2 + (xx - (w - 1) / 2) ** 2 <= radius**2
        pixels[aperture] = config["exterior_fill_uint8"]
        frames.append(
            np.asarray(Image.fromarray(pixels).resize((16, 16), Image.Resampling.BOX))
        )
    x = torch.from_numpy(np.stack(frames)).float()[:, None, None] / 255
    return replace(data, frames=x, features=descriptors(x))


def run_fold(task):
    root, stage, fold_number, study, cfg, smoke = task
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    d = load_corpus(root, "companion")
    name, train, val, test = list(partitions(d, cfg))[fold_number]
    settings = dict(cfg[study])
    methods, seeds = cfg["methods"], cfg["seeds"]
    if smoke:
        settings["epochs"] = 1
        seeds = seeds[:1]
    if study == "full":
        conditions = [
            ("full100", train, width, "clean", d)
            for width in settings["feature_counts"]
        ]
    else:
        nested = list(sizes(train, d, cfg, fold_number))
        if smoke:
            nested = [nested[0], nested[1], nested[-1]]
        conditions = [(size, tr, 5, "clean", d) for size, tr in nested]
        conditions.append(
            ("full100", train, 5, "exterior", exterior_corpus(root, d, cfg))
        )
    runs, logs, predictions = [], [], []
    manifest = {
        "fingerprint": d.fingerprint,
        "train": {},
        "validation": val.tolist(),
        "test": test.tolist(),
    }
    for size, tr, width, view, corpus in conditions:
        manifest["train"][size] = tr.tolist()
        split_groups = [set(d.group[idx]) for idx in (tr, val, test)]
        if any(split_groups[a] & split_groups[b] for a, b in [(0, 1), (0, 2), (1, 2)]):
            raise ValueError(f"Group overlap in {name}/{size}")
        x, f, y = corpus.frames, corpus.features[:, :width], corpus.target
        mean, scale = f[tr].mean(0), f[tr].std(0, unbiased=False)
        scale = torch.where(scale > 1e-7, scale, 1.0)
        median = float(np.median(y[tr].numpy()))
        if view == "exterior":
            manifest["exterior_sha256"] = hashlib.sha256(
                x.numpy().tobytes()
            ).hexdigest()
        for seed in seeds:
            for method in methods if view == "clean" else ["plain"]:
                key = dict(
                    fold=name,
                    subset=size,
                    features=width,
                    view=view,
                    method=method,
                    seed=seed,
                )
                factory = FourBlock if study == "full" else Regressor
                model = factory(
                    "fusion5" if method == "plain" else method, seed, mean, scale
                )
                start = time.perf_counter()
                model, history, selected = fit_model(
                    model,
                    x,
                    f,
                    y,
                    tr,
                    val,
                    seed,
                    settings,
                    settings.get("steps_per_check"),
                )
                seconds = time.perf_counter() - start
                steps = settings.get(
                    "steps_per_check", math.ceil(len(tr) / settings["batch_size"])
                )
                for row in history:
                    logs.append({**key, **row, "updates": row["epoch"] * steps})
                with torch.inference_mode():
                    pred = model(x[test], f[test]).numpy()
                    sample = (x[test[:1]], f[test[:1]])
                    ms = latency(partial(model, *sample))
                trainable = sum(
                    p.numel() for p in model.parameters() if p.requires_grad
                )
                count = sum(p.numel() for p in model.parameters())
                if study == "full" and model.filter is not None:
                    count += model.filter.numel()
                runs.append(
                    {
                        **key,
                        **metrics(y[test].numpy(), pred),
                        "n_train": len(tr),
                        "n_groups": len(split_groups[0]),
                        "n_test": len(test),
                        "selected_check": selected,
                        "selected_updates": steps * selected,
                        "executed_updates": history[-1]["epoch"] * steps,
                        "train_s": seconds,
                        "inference_ms": ms,
                        "parameters": count,
                        "trainable": trainable,
                        "median_baseline_mae": np.abs(y[test].numpy() - median).mean(),
                    }
                )
                predictions.extend(
                    {
                        **key,
                        "row": int(i),
                        "group": int(d.group[i]),
                        "base": int(d.base[i]),
                        "target": y[i].item(),
                        "prediction": float(p),
                    }
                    for i, p in zip(test, pred, strict=True)
                )
    for label, values in [
        ("runs", runs),
        ("history", logs),
        ("predictions", predictions),
    ]:
        pd.DataFrame(values).to_csv(stage / f"{name}-{label}.csv", index=False)
    return name, manifest


def execute(root, out, study, config_path, jobs, smoke):
    cfg = json.loads(config_path.read_text())
    if jobs < 1:
        raise ValueError("jobs must be positive")
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(1)
    d = load_corpus(root, "companion")
    reference = json.loads((HERE / "results/companion/manifest.json").read_text())
    if (
        d.fingerprint != reference["fingerprint"]
        or cfg["source_revision"] != reference["config"]["source_revision"]
    ):
        raise ValueError("Input differs from the locked companion study")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temporary:
        stage = Path(temporary)
        folds = [0] if smoke else list(range(len(np.unique(d.group))))
        tasks = [(root, stage, number, study, cfg, smoke) for number in folds]
        started = time.perf_counter()
        splits = {}
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=jobs, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            futures = [pool.submit(run_fold, task) for task in tasks]
            for future in concurrent.futures.as_completed(futures):
                name, manifest = future.result()
                splits[name] = manifest
                print("Completed", study, name, flush=True)
        package = stage / "complete"
        package.mkdir()
        for label in ("runs", "history", "predictions"):
            files = [
                pd.read_csv(p, float_precision="round_trip")
                for p in sorted(stage.glob(f"outer*-{label}.csv"))
            ]
            pd.concat(files, ignore_index=True).to_csv(
                package / f"{label}.csv.gz",
                index=False,
                compression={"method": "gzip", "mtime": 0},
            )
        metadata = {
            "study": study,
            "smoke": smoke,
            "jobs": jobs,
            "wall_s": time.perf_counter() - started,
            "torch": torch.__version__,
            "python": platform.python_version(),
            "machine": platform.machine(),
            "torch_threads_per_worker": 1,
            "config": cfg,
            "splits": splits,
        }
        (package / "manifest.json").write_text(
            json.dumps(metadata, sort_keys=True, separators=(",", ":")) + "\n"
        )
        if out.exists():
            raise FileExistsError(out)
        os.rename(package, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--study", choices=["full", "size"], required=True)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--config", type=Path, default=HERE / "grouped_config.json")
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    execute(a.root, a.out, a.study, a.config, a.jobs, a.smoke)
