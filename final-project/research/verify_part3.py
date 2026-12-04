"""Recompute the historical fusion table only after proving exact test-row coverage."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from data import part3_table
from run import metrics


def verify(root, participant_map=None, expect_archive=False):
    joined, groups = part3_table(root, participant_map)
    test = joined.loc[
        joined.split == "test", ["instance_id", "se_diopters", "base_image"]
    ]
    p = pd.read_csv(root / "results1/fusion_test_predictions.csv").merge(
        test, on="instance_id", how="outer", validate="1:1", indicator=True
    )
    if (
        not p._merge.eq("both").all()
        or not np.isfinite(p.se_true).all()
        or not np.allclose(p.se_true, p.se_diopters, rtol=0, atol=1e-6)
    ):
        raise ValueError("Predictions do not match test rows and targets")
    result = {
        "split_counts": joined.groupby("split").size().to_dict(),
        "bases": joined.base_image.nunique(),
        "bases_by_split": joined.groupby("split").base_image.nunique().to_dict(),
        "evaluation_groups": groups.nunique(),
        "grouping": "participant" if participant_map else "base_image",
    }
    if expect_archive and (
        result["split_counts"] != {"train": 2138, "val": 446, "test": 416}
        or result["bases_by_split"] != {"train": 10, "val": 2, "test": 2}
    ):
        raise ValueError("Input does not match the archived Part 3 evaluation cohort")
    for name in ["F5", "F7"]:
        pred = p["se_pred_fusion_" + name]
        if not np.isfinite(pred).all():
            raise ValueError("Nonfinite prediction")
        result[name] = metrics(p.se_true, pred)
        result[name]["within050_count"] = int(((pred - p.se_true).abs() <= 0.5).sum())
        result[name]["n"] = len(p)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--participant-map", type=Path)
    parser.add_argument("--expect-archive", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            verify(args.root, args.participant_map, args.expect_archive), indent=2
        )
    )
