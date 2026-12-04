"""Reduce archived summaries and held-out predictions using equal group weights."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, spearmanr

from run import HERE, metrics


def paired(values):
    d = np.asarray(values, dtype=float)
    rng = np.random.default_rng(87451)
    reps = rng.choice(d, size=(20000, len(d))).mean(axis=1)
    low, high = np.quantile(reps, [0.025, 0.975])
    nonzero = d[d != 0]
    return dict(
        groups=len(d),
        mean_delta=d.mean(),
        sd=d.std(ddof=1),
        lo=low,
        hi=high,
        lower=int(sum(d < 0)),
        tied=int(sum(d == 0)),
        higher=int(sum(d > 0)),
        sign_p=binomtest(int(sum(nonzero < 0)), len(nonzero)).pvalue
        if len(nonzero)
        else 1.0,
    )


def archive(out):
    source = HERE.parent
    folds = pd.read_csv(source / "eeye_grouped_results.csv")
    scores = pd.read_csv(source / "eeye_epochs.csv")
    if (
        folds.duplicated(["base_image", "method"]).any()
        or scores.duplicated(["method", "seed", "epoch"]).any()
    ):
        raise ValueError("Repeated evidence rows")
    if (
        not folds.groupby("method").sequences.sum().eq(3000).all()
        or len(folds) != 70
        or len(scores) != 99
    ):
        raise ValueError("Unexpected archive coverage")
    expected_methods = {"F5", "Hand-designed", "Random 7", "Random 19", "Random 43"}
    if (
        set(folds.method) != expected_methods
        or folds.base_image.nunique() != 14
        or not folds.groupby("base_image").method.nunique().eq(5).all()
        or not folds.groupby("base_image").sequences.nunique().eq(1).all()
        or not folds.sequences.gt(0).all()
    ):
        raise ValueError("Unmatched archival method or base cohorts")
    counts = folds.sequences * folds.within_half_pct / 100
    if not np.allclose(counts, np.round(counts), atol=1e-7, rtol=0):
        raise ValueError("Archived tolerance rates do not match sequence denominators")
    expected_epochs = pd.MultiIndex.from_product(
        [["He", "Xavier", "Hand-designed"], [7, 19, 43], range(11)]
    )
    actual_epochs = pd.MultiIndex.from_frame(scores[["method", "seed", "epoch"]])
    if len(expected_epochs.difference(actual_epochs)):
        raise ValueError("Missing archived initialization, seed or epoch")
    files = ["eeye_epochs.csv", "eeye_grouped_results.csv", "eeye_part3.ipynb"]
    (out / "archive_hashes.json").write_text(
        json.dumps(
            {f: hashlib.sha256((source / f).read_bytes()).hexdigest() for f in files},
            indent=2,
        )
        + "\n"
    )
    folds.groupby("method")[["mae_D", "within_half_pct"]].agg(["mean", "std"]).to_csv(
        out / "archive_folds.csv"
    )
    scores.groupby(["method", "epoch"])[["mae_D", "within_half_pct"]].agg(
        ["mean", "std"]
    ).to_csv(out / "archive_epochs.csv")
    rows = []
    for metric in ["mae_D", "within_half_pct"]:
        wide = folds.pivot(index="base_image", columns="method", values=metric)
        for ref in ["F5", "Random 7", "Random 19", "Random 43"]:
            rows.append(
                dict(
                    metric=metric,
                    reference=ref,
                    **paired(wide["Hand-designed"] - wide[ref]),
                )
            )
    pd.DataFrame(rows).to_csv(out / "archive_paired.csv", index=False)


def summarize(folder, out):
    pred = pd.read_csv(folder / "predictions.csv.gz")
    runs = pd.read_csv(folder / "runs.csv")
    core = runs[runs.fold.str.startswith("outer")]
    cols = list(metrics(np.array([0.0, 1.0]), np.array([0.0, 1.0]))) + [
        "inference_ms",
        "train_s",
        "parameters",
    ]
    means = core.groupby(["method", "fold"])[cols].mean()
    means.to_csv(out / "fold_means.csv")
    means.groupby(level="method").agg(["mean", "std"]).to_csv(out / "models.csv")
    core.groupby(["method", "seed"])[cols].mean().groupby("method").agg(
        ["mean", "std"]
    ).to_csv(out / "seed_variation.csv")
    table = means.mae.unstack("method")
    rows = [
        dict(method=a, reference=b, **paired(table[a] - table[b]))
        for a, b in [
            ("program_fixed", "random_fixed"),
            ("program_fixed", "fusion5"),
            ("program_tuned", "random_tuned"),
            ("program_tuned", "program_fixed"),
            ("program_tuned", "he"),
            ("program_tuned", "xavier"),
        ]
    ]
    pd.DataFrame(rows).to_csv(out / "paired.csv", index=False)
    sizes = runs[~runs.fold.str.startswith("outer")]
    sizes.groupby(["fold", "method", "n_train", "n_groups"])[cols].agg(
        ["mean", "std"]
    ).to_csv(out / "sizes.csv")
    outer = pred[pred.fold.str.startswith("outer")]
    p = (
        outer[outer.method == "program_fixed"]
        .groupby(["row", "group", "base", "target", "brightness"])
        .prediction.agg(prediction="mean", spread="std")
        .reset_index()
    )
    if p.spread.isna().any() or p.row.duplicated().any():
        raise ValueError("Incomplete out-of-fold ensemble")
    p["residual"] = p.prediction - p.target
    p["ae"] = p.residual.abs()
    p.to_csv(out / "ensemble.csv.gz", index=False)
    p["target_band"] = pd.cut(
        p.target, [-np.inf, -2, -0.5, 0.5, 2, np.inf], include_lowest=True
    )
    p["brightness_band"] = pd.qcut(p.brightness, 3, duplicates="drop")
    rec = []
    for field in ["base", "group", "target_band", "brightness_band"]:
        for band, s in p.groupby(field, observed=True):
            rec.append(
                dict(
                    axis=field,
                    band=str(band),
                    n=len(s),
                    groups=s.group.nunique(),
                    **metrics(s.target, s.prediction),
                )
            )
    pd.DataFrame(rec).to_csv(out / "errors.csv", index=False)
    p.nlargest(10, "ae")[
        ["row", "group", "base", "target", "prediction", "ae", "spread"]
    ].to_csv(out / "largest_errors.csv", index=False)
    spread = dict(
        **metrics(p.target, p.prediction),
        n=len(p),
        mean_seed_sd=p.spread.mean(),
        spearman_sd_abs_error=spearmanr(p.spread, p.ae).statistic,
    )
    (out / "uncertainty.json").write_text(json.dumps(spread, indent=2) + "\n")
    if (folder / "robustness.csv").exists():
        rb = pd.read_csv(folder / "robustness.csv").merge(
            core[["fold", "seed", "method", "mae"]],
            on=["fold", "seed", "method"],
            suffixes=("", "_clean"),
            validate="many_to_one",
        )
        rb["delta"] = rb.mae - rb.mae_clean
        rb.groupby(["method", "condition", "fold"])[["mae", "delta"]].mean().groupby(
            ["method", "condition"]
        ).agg(["mean", "std"]).to_csv(out / "challenges.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    archive(args.output)
    summarize(args.input, args.output)
