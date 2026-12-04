"""Build vector figures from archived fold scores and the companion run artifacts."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from model import initial_filter

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.18,
        "svg.fonttype": "none",
        "svg.hashsalt": "eeye",
    }
)
COLORS = ["#136f78", "#ac4b24", "#4a5899", "#58742c", "#97547a"]
NAMES = {
    "ridge": "Ridge (5)",
    "mlp5": "MLP (5)",
    "cnn": "Image CNN",
    "fusion5": "Fusion (5)",
    "fusion7": "Fusion (7)",
    "program_fixed": "Programmed, fixed",
    "random_fixed": "Random, fixed",
    "program_tuned": "Programmed, trainable",
    "random_tuned": "Random, trainable",
    "he": "He, trainable",
    "xavier": "Xavier, trainable",
}
TRIO = ["fusion5", "random_fixed", "program_fixed"]


def diagram(ax, columns):
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    prev = []
    for i, col in enumerate(columns):
        x = 0.12 + i * 0.76 / (len(columns) - 1)
        current = []
        for j, label in enumerate(col):
            y = 0.5 + (j - (len(col) - 1) / 2) * 0.28
            for px, py in prev:
                ax.annotate(
                    "",
                    (x - 0.093, y),
                    (px + 0.093, py),
                    arrowprops={"arrowstyle": "->", "color": "#708387"},
                )
            ax.text(
                x,
                y,
                label,
                ha="center",
                va="center",
                fontsize=9,
                bbox=dict(
                    boxstyle="round,pad=.5", facecolor="#eef5f4", edgecolor="#316d73"
                ),
            )
            current.append((x, y))
        prev = current


def draw(folder, out):
    out.mkdir(exist_ok=True, parents=True)

    def save(name):
        path = out / (name + ".svg")
        plt.gcf().savefig(path, bbox_inches="tight", metadata={"Date": None})
        path.write_text(
            "\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n"
        )
        plt.close()

    runs = pd.read_csv(folder / "runs.csv")
    history = pd.read_csv(folder / "epochs.csv.gz")
    p = pd.read_csv(folder / "predictions.csv.gz")
    core = runs[runs.fold.str.startswith("outer")]
    fold = core.groupby(["method", "fold"]).mean(numeric_only=True)
    ensemble = (
        p[p.fold.str.startswith("outer") & p.method.eq("program_fixed")]
        .groupby(["row", "target"])
        .prediction.mean()
        .reset_index()
    )
    _, ax = plt.subplots(figsize=(10, 2.4))
    diagram(
        ax,
        [
            ["Camera background\n+ synthetic target"],
            ["Render crescent\n160 × 160 crop"],
            ["Hold out person\nboth eyes together"],
            ["Train + validate\non other people"],
            ["Predict held-out\nsynthetic diopter"],
        ],
    )
    save("pipeline")
    _, ax = plt.subplots(figsize=(10, 3.4))
    diagram(
        ax,
        [
            ["16 × 16 grayscale\nframe(s)"],
            [
                "4, 8 channel CNN\n16-unit embedding",
                "5 pixel descriptors\n12-unit MLP",
                "Spatial projection\n1 scalar",
            ],
            ["Concatenate\n29 values"],
            ["24-unit ReLU\nlinear output (D)"],
        ],
    )
    save("architecture")
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 3), layout="constrained")
    for ax, method in zip(axes, ["random_fixed", "program_fixed"]):
        img = ax.imshow(
            initial_filter(method, 7).reshape(16, 16),
            cmap="RdBu_r",
            vmin=-1 / 16,
            vmax=1 / 16,
        )
        ax.set_title(NAMES[method])
        ax.axis("off")
    fig.colorbar(img, ax=axes, ticks=[-1 / 16, 0, 1 / 16], label="Weight")
    save("filters")
    means = fold.mae.groupby(level="method").agg(["mean", "std"]).sort_values("mean")
    _, ax = plt.subplots(figsize=(7, 4.4))
    ax.errorbar(
        means["mean"],
        range(len(means)),
        xerr=means["std"],
        fmt="o",
        color=COLORS[0],
        capsize=3,
    )
    ax.set(
        yticks=range(len(means)),
        yticklabels=[NAMES[k] for k in means.index],
        xlabel="Held-out MAE (D)",
    )
    ax.invert_yaxis()
    save("models")
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.1), sharey=True, layout="constrained")
    # A fixed fold and seed keep early stopping visible without averaging survivor trajectories.
    first = history[(history.fold == "outer00") & (history.seed == 7)]
    for ax, metric in zip(axes, ["train_mae", "val_mae"]):
        for color, method in zip(
            COLORS, ["he", "xavier", "random_tuned", "program_tuned"]
        ):
            part = first[first.method == method]
            ax.plot(
                part.epoch, part[metric], label=NAMES[method].split(",")[0], color=color
            )
        ax.set(
            xlabel="Epoch",
            title="Training" if metric == "train_mae" else "Grouped validation",
        )
    axes[0].set_ylabel("MAE (D)")
    axes[1].legend(fontsize=8)
    save("loss")
    _, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.scatter(ensemble.target, ensemble.prediction, alpha=0.32, s=10, color=COLORS[0])
    ax.plot([-4, 4], [-4, 4], "--", color="black", lw=1)
    ax.set(xlabel="Synthetic target (D)", ylabel="Ensemble prediction (D)")
    save("predicted")
    _, ax = plt.subplots(figsize=(6, 3.2))
    ax.hist(
        ensemble.prediction - ensemble.target,
        bins=28,
        color=COLORS[0],
        edgecolor="white",
    )
    ax.axvline(0, color="black", lw=1)
    ax.set(xlabel="Prediction minus synthetic target (D)", ylabel="Rendered images")
    save("residuals")
    archive = pd.read_csv(
        Path(__file__).resolve().parent.parent / "eeye_grouped_results.csv"
    )
    _, ax = plt.subplots(figsize=(7, 3.1))
    for color, method in zip(COLORS, ["F5", "Hand-designed"]):
        part = (
            archive[archive.method == method]
            .assign(base=lambda x: x.base_image.str.extract(r"(\d+)")[0].astype(int))
            .sort_values("base")
        )
        ax.plot(range(1, len(part) + 1), part.mae_D, "o-", color=color, label=method)
    ax.set(
        xticks=range(1, len(part) + 1),
        xticklabels=part.base,
        xlabel="Held-out Part 3 base image (file number)",
        ylabel="Ridge MAE (D)",
    )
    ax.legend()
    save("archive_folds")
    fig, axes = plt.subplots(
        1, 2, figsize=(8.6, 3.4), sharey=True, layout="constrained"
    )
    for ax, prefix, field in zip(axes, ["rows", "groups"], ["n_train", "n_groups"]):
        for color, method in zip(COLORS, TRIO):
            part = runs[
                ((runs.fold.str.startswith(prefix)) | (runs.fold == "full100"))
                & (runs.method == method)
            ]
            stats = part.groupby(field).mae.agg(["mean", "std"])
            ax.plot(stats.index, stats["mean"], "o-", color=color, label=NAMES[method])
            ax.fill_between(
                stats.index,
                stats["mean"] - stats["std"],
                stats["mean"] + stats["std"],
                color=color,
                alpha=0.09,
            )
        ax.set_xlabel(
            "Training images" if prefix == "rows" else "Training participants"
        )
    axes[0].set_ylabel("Test MAE (D)")
    axes[1].legend(fontsize=8)
    save("sample_efficiency")
    rb = pd.read_csv(folder / "robustness.csv").merge(
        core[["fold", "method", "seed", "mae"]],
        on=["fold", "method", "seed"],
        suffixes=("", "_clean"),
    )
    rb["delta"] = rb.mae - rb.mae_clean
    _, ax = plt.subplots(figsize=(7.2, 3.5))
    for i, (color, method) in enumerate(zip(COLORS, TRIO)):
        delta = (
            rb[rb.method == method]
            .groupby(["condition", "fold"])
            .delta.mean()
            .groupby("condition")
            .agg(["mean", "std"])
        )
        ax.errorbar(
            np.arange(len(delta)) + (i - 1) * 0.15,
            delta["mean"],
            yerr=delta["std"],
            fmt="o",
            capsize=2,
            color=color,
            label=NAMES[method],
        )
    ax.axhline(0, color="black", lw=0.7)
    ax.set(
        xticks=range(len(delta)),
        xticklabels=[s.replace("_", " ") for s in delta.index],
        ylabel="Change in MAE (D)",
    )
    ax.legend(fontsize=8, ncol=3)
    save("robustness")
    _, ax = plt.subplots(figsize=(6.3, 3.3))
    grid = (
        ensemble.assign(ae=(ensemble.prediction - ensemble.target).abs())
        .groupby("target")
        .ae.agg(["mean", "std"])
    )
    ax.plot(grid.index, grid["mean"], "o-", color=COLORS[0], ms=3)
    ax.fill_between(
        grid.index,
        (grid["mean"] - grid["std"]).clip(lower=0),
        grid["mean"] + grid["std"],
        alpha=0.12,
        color=COLORS[0],
    )
    ax.set(xlabel="Synthetic target grid point (D)", ylabel="Absolute error (D)")
    save("ranges")
    _, ax = plt.subplots(figsize=(6.5, 3.6))
    for method in ["ridge", "mlp5", "cnn", "fusion5", "program_fixed"]:
        part = core[core.method == method]
        ax.scatter(
            part.inference_ms.median(), part.mae.mean(), label=NAMES[method], s=45
        )
    ax.set(
        xlabel="Median single-input forward time (ms, x86 CPU)",
        ylabel="Mean held-out MAE (D)",
    )
    ax.legend(fontsize=8, ncol=2)
    save("efficiency")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    draw(a.input, a.output)
