"""Verify predictions against manifests, then summarize variation over people and seeds."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyze import paired
from run import HERE, metrics

CONDITION = ["subset", "features", "view", "method"]
KEY = [*CONDITION, "fold", "seed"]
SCORES = [
    "mae",
    "rmse",
    "median_ae",
    "bias",
    "r2",
    "within025",
    "within050",
    "within100",
]


def verify_runs(folder):
    meta = json.loads((folder / "manifest.json").read_text())
    if meta["smoke"]:
        raise ValueError("Smoke output cannot be used as research evidence")
    cfg = meta["config"]
    runs = pd.read_csv(folder / "runs.csv.gz").set_index(KEY, verify_integrity=True)
    pred = pd.read_csv(folder / "predictions.csv.gz")
    hist = pd.read_csv(folder / "history.csv.gz")
    if pred.duplicated(KEY + ["row"]).any() or hist.duplicated(KEY + ["epoch"]).any():
        raise ValueError("Duplicate prediction or checkpoint record")
    reference = json.loads((HERE / "results/companion/manifest.json").read_text())
    folds = {f for f in reference["splits"] if f.startswith("outer")}
    if set(meta["splits"]) != folds:
        raise ValueError("Incomplete outer folds")
    expected = set()
    for fold in sorted(folds):
        s = meta["splits"][fold]
        original = reference["splits"][fold]
        if (
            s["test"] != original["test"]
            or s["validation"] != original["validation"]
            or s["train"]["full100"] != original["train"]
            or s["fingerprint"] != reference["fingerprint"]
        ):
            raise ValueError(f"Outer split or input fingerprint changed in {fold}")
        widths = cfg["full"]["feature_counts"] if meta["study"] == "full" else [5]
        subsets = {"full100"}
        if meta["study"] == "size":
            subsets.update(
                f"{kind}{round(f * 100):02d}"
                for kind in ("rows", "groups")
                for f in cfg["fractions"]
                if f < 1
            )
            for kind in ("rows", "groups"):
                previous = set()
                for fraction in cfg["fractions"]:
                    tag = (
                        f"{kind}{round(fraction * 100):02d}"
                        if fraction != 1
                        else "full100"
                    )
                    chosen = set(s["train"][tag])
                    if not previous.issubset(chosen) or not chosen.issubset(
                        original["train"]
                    ):
                        raise ValueError("Non-nested sample-size training partition")
                    previous = chosen
        if set(s["train"]) != subsets:
            raise ValueError("Unexpected training subsets")
        for seed in cfg["seeds"]:
            for subset in subsets:
                for width in widths:
                    for method in cfg["methods"]:
                        expected.add((subset, width, "clean", method, fold, seed))
            if meta["study"] == "size":
                expected.add(("full100", 5, "exterior", "plain", fold, seed))
    histories = hist.groupby(KEY, sort=False)
    groups = pred.groupby(KEY, sort=False)
    if (
        set(runs.index) != expected
        or set(histories.groups) != expected
        or set(groups.groups) != expected
    ):
        raise ValueError("Incomplete or unexpected fit matrix")
    for key, rows in groups:
        subset, _, _, _, fold, _ = key
        manifest = meta["splits"][fold]
        fit = runs.loc[key]
        if (
            sorted(rows.row) != sorted(manifest["test"])
            or rows.group.nunique() != 1
            or len(rows) != fit.n_test
            or len(manifest["train"][subset]) != fit.n_train
        ):
            raise ValueError(f"Evaluation cohort mismatch: {key}")
        values = metrics(rows.target, rows.prediction)
        if not np.allclose(
            [values[k] for k in SCORES], fit[SCORES].values, rtol=2e-6, atol=1e-6
        ):
            raise ValueError(f"Prediction-derived scores differ: {key}")
        h = histories.get_group(key).sort_values("epoch")
        if not np.array_equal(h.epoch, np.arange(len(h))):
            raise ValueError("Missing validation checkpoints")
        best = h.iloc[h.val_mae.argmin()]
        if (
            best.epoch != fit.selected_check
            or best.updates != fit.selected_updates
            or h.updates.iloc[-1] != fit.executed_updates
        ):
            raise ValueError(
                f"Selected checkpoint does not match validation history: {key}"
            )
    identity = pred[["row", "group", "base", "target"]].drop_duplicates()
    if identity.row.duplicated().any() or len(identity) != sum(
        len(meta["splits"][f]["test"]) for f in folds
    ):
        raise ValueError("Row identities differ across methods")
    for fold, s in meta["splits"].items():
        group_by_row = identity.set_index("row").group
        tr, va, te = (
            set(group_by_row.loc[ids])
            for ids in (s["train"]["full100"], s["validation"], s["test"])
        )
        if tr & va or tr & te or va & te or len(te) != 1:
            raise ValueError("Subject leakage")
    return runs.reset_index(), {
        "fits": len(runs),
        "held_out_predictions": len(pred),
        "checkpoint_rows": len(hist),
        "unique_renders": len(identity),
        "participants": len(folds),
        "wall_s": meta["wall_s"],
    }


def summarize(root, out):
    all_runs, counts = [], {}
    for study in ("full", "size"):
        runs, counts[study] = verify_runs(root / study)
        all_runs.append(runs.assign(study=study))
    out.mkdir(exist_ok=False, parents=True)
    records = pd.concat(all_runs, ignore_index=True)
    cols = [
        *SCORES,
        "n_train",
        "n_groups",
        "train_s",
        "inference_ms",
        "parameters",
        "trainable",
        "median_baseline_mae",
        "selected_updates",
        "executed_updates",
    ]
    keys = ["study", *CONDITION]
    folds = records.groupby([*keys, "fold"])[cols].mean().reset_index()
    folds.to_csv(out / "fold_means.csv", index=False)
    mean = folds.groupby(keys)[cols].mean()
    fold_sd = folds.groupby(keys)[SCORES].std().add_suffix("_fold_sd")
    seed_sd = (
        records.groupby([*keys, "seed"])[SCORES]
        .mean()
        .groupby(keys)[SCORES]
        .std()
        .add_suffix("_seed_sd")
    )
    mean.join([fold_sd, seed_sd]).to_csv(out / "models.csv")
    pairs = []
    for key, block in folds[folds.view == "clean"].groupby(
        ["study", "subset", "features"]
    ):
        for metric in ["mae", "within050"]:
            table = block.pivot(index="fold", columns="method", values=metric)
            for reference in ["random_fixed", "plain"]:
                pairs.append(
                    dict(
                        study=key[0],
                        subset=key[1],
                        features=key[2],
                        metric=metric,
                        method="program_fixed",
                        reference=reference,
                        **paired(table.program_fixed - table[reference]),
                    )
                )
    exterior = folds[folds.view == "exterior"].set_index("fold")
    pairs.append(
        dict(
            study="size",
            subset="full100",
            features=5,
            metric="mae",
            method="exterior_fusion",
            reference="training_median",
            **paired(exterior.mae - exterior.median_baseline_mae),
        )
    )
    pd.DataFrame(pairs).to_csv(out / "paired.csv", index=False)
    (out / "verification.json").write_text(json.dumps(counts, indent=2) + "\n")


def figures(summary, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from figures import COLORS

    out.mkdir(parents=True, exist_ok=True)
    folds = pd.read_csv(summary / "fold_means.csv")
    _, ax = plt.subplots(figsize=(7, 4.1), layout="constrained")
    for i, width in enumerate([5, 7]):
        data = folds[(folds.study == "full") & (folds.features == width)].pivot(
            index="fold", columns="method", values="mae"
        )
        delta = data.program_fixed - data.random_fixed
        pos = np.arange(len(data)) + 0.12 * (2 * i - 1)
        ax.scatter(pos, delta, color=COLORS[i], label=f"{width} descriptors", zorder=3)
    ax.axhline(0, color="black", lw=0.9)
    ax.set(
        xticks=range(len(data)),
        xticklabels=[str(i + 1) for i in range(len(data))],
        xlabel="Held-out participant (ordinal)",
        ylabel="Programmed minus random MAE (D)",
    )
    ax.legend(ncol=2)
    plt.savefig(out / "grouped_full.svg", bbox_inches="tight", metadata={"Date": None})
    plt.close()
    pairs = pd.read_csv(summary / "paired.csv")
    ref = pairs[
        (pairs.study == "size")
        & (pairs.method == "program_fixed")
        & (pairs.reference == "random_fixed")
        & (pairs.metric == "mae")
    ].set_index("subset")
    clean = folds[
        (folds.study == "size")
        & (folds.view == "clean")
        & (folds.method == "program_fixed")
    ]
    fig, axes = plt.subplots(
        1, 2, figsize=(8.5, 3.7), layout="constrained", sharey=True
    )
    for ax, kind, field, label in zip(
        axes,
        ["rows", "groups"],
        ["n_train", "n_groups"],
        ["Training renders", "Training participants"],
    ):
        tags = [f"{kind}{p:02d}" for p in [10, 25, 50, 75]] + ["full100"]
        x = clean.groupby("subset")[field].mean().loc[tags].to_numpy()
        y = ref.loc[tags]
        ax.axhline(0, color="black", lw=0.8)
        ax.plot(x, y.mean_delta, marker="o", color=COLORS[0])
        ax.fill_between(x, y.lo, y.hi, color=COLORS[0], alpha=0.18)
        ax.set(xticks=x, xticklabels=[str(round(t)) for t in x], xlabel=label)
    axes[0].set_ylabel("Programmed minus random MAE (D)")
    fig.savefig(out / "grouped_sizes.svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", type=Path, help="Folder containing full/ and size/ results")
    p.add_argument(
        "summary", type=Path, help="Fresh destination for verified summary tables"
    )
    p.add_argument("--figures", type=Path)
    a = p.parse_args()
    summarize(a.runs, a.summary)
    if a.figures:
        figures(a.summary, a.figures)
