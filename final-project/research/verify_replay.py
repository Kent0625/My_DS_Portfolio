"""Compare a new run to the archived artifacts; time and serialization are host-specific."""

import argparse
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analyze import paired
from run import HERE


def compare_table(old, new, skip=(), normalize_plain=False):
    a, b = [
        pd.read_csv(path, float_precision="round_trip").drop(columns=list(skip))
        for path in (old, new)
    ]
    if normalize_plain:
        # The first follow-up run used the inherited plain-arm label at both widths.
        for frame in (a, b):
            frame["method"] = frame.method.replace({"fusion5": "plain"})
    if list(a.columns) != list(b.columns) or a.shape != b.shape:
        raise ValueError(f"Schema or row count mismatch in {old.name}")
    numeric = a.select_dtypes("number").columns
    if not a.drop(columns=numeric).equals(b.drop(columns=numeric)):
        raise ValueError(f"Different categorical keys in {old.name}")
    different = [col for col in numeric if not a[col].equals(b[col])]
    return {
        "rows": len(a),
        "exact": a.equals(b),
        "max_abs_difference": {
            col: float(
                np.nanmax(
                    np.abs(a[col].to_numpy(dtype=float) - b[col].to_numpy(dtype=float))
                )
            )
            for col in different
        },
    }


def compare(core, transfer=None, four=None, grouped=None):
    archive = HERE / "results"
    report = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "machine": platform.machine(),
    }
    original, replay = [
        json.loads((p / "manifest.json").read_text())
        for p in [archive / "companion", core]
    ]
    flags = {
        field: original[field] == replay[field]
        for field in ["config", "splits", "fingerprint"]
    }
    if not all(flags.values()):
        raise ValueError("Changed corpus, configuration or partition")
    report["core_manifest_equal"] = flags
    report["core"] = {
        name: compare_table(archive / "companion" / name, core / name, skip)
        for name, skip in [
            ("runs.csv", ["train_s", "inference_ms"]),
            ("epochs.csv.gz", []),
            ("predictions.csv.gz", []),
            ("robustness.csv", []),
        ]
    }
    scores = pd.read_csv(core / "runs.csv")
    t = (
        scores[scores.fold.str.startswith("outer")]
        .groupby(["fold", "method"])
        .mae.mean()
        .unstack()
    )
    report["compact_primary_replay"] = paired(t.program_fixed - t.random_fixed)
    for key, folder, files in [
        (
            "transfer",
            transfer,
            [
                ("history.csv", []),
                ("predictions.csv", []),
                ("scores.csv", ["shared_cache_s", "head_train_s", "inference_ms"]),
            ],
        ),
        (
            "four_block",
            four,
            [
                ("epochs.csv", []),
                ("predictions.csv", []),
                ("runs.csv", ["train_s", "inference_ms"]),
            ],
        ),
    ]:
        if folder is not None:
            report[key] = {
                name: compare_table(archive / key / name, folder / name, skip)
                for name, skip in files
            }
    if grouped:
        report["grouped"] = {}
        for study in ("full", "size"):
            first, second = [p / study for p in grouped]
            one, two = [
                json.loads((p / "manifest.json").read_text()) for p in (first, second)
            ]
            config_one = dict(one["config"])
            config_one["methods"] = [
                "plain" if m == "fusion5" else m for m in config_one["methods"]
            ]
            if (
                one["study"] != two["study"]
                or one["splits"] != two["splits"]
                or config_one != two["config"]
                or one["smoke"]
                or two["smoke"]
            ):
                raise ValueError(
                    "Follow-up replay used different data, splits or settings"
                )
            report["grouped"][study] = {
                name: compare_table(
                    first / name, second / name, skip, normalize_plain=True
                )
                for name, skip in [
                    ("history.csv.gz", []),
                    ("predictions.csv.gz", []),
                    ("runs.csv.gz", ["train_s", "inference_ms"]),
                ]
            }
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("core", type=Path)
    p.add_argument("--transfer", type=Path)
    p.add_argument("--four-block", type=Path)
    p.add_argument("--grouped", nargs=2, type=Path, metavar=("REFERENCE", "REPLAY"))
    a = p.parse_args()
    print(
        json.dumps(
            compare(a.core, a.transfer, a.four_block, a.grouped),
            indent=2,
            allow_nan=False,
        )
    )
