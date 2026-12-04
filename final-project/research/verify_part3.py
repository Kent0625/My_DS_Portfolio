"""Recompute the historical fusion table only after proving exact test-row coverage."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from run import metrics


def verify(root):
    data = pd.read_csv(root / "simulation_output1/data.csv")
    splits = pd.read_csv(root / "results1/splits.csv")
    keys = ["instance_id", "base_image", "category", "se_diopters"]
    joined = data.merge(
        splits[keys + ["split"]], on=keys, how="outer", indicator=True, validate="1:1"
    )
    if not joined.instance_id.is_unique or not joined._merge.eq("both").all():
        raise ValueError("Split coverage failed")
    if joined.groupby("base_image").split.nunique().ne(1).any():
        raise ValueError("A base image crosses splits")
    test = joined.loc[joined.split == "test", ["instance_id", "se_diopters"]]
    p = pd.read_csv(root / "results1/fusion_test_predictions.csv").merge(
        test, on="instance_id", how="outer", validate="1:1", indicator=True
    )
    if not p._merge.eq("both").all() or not np.allclose(p.se_true, p.se_diopters):
        raise ValueError("Predictions do not match test rows and targets")
    result = {
        "split_counts": joined.groupby("split").size().to_dict(),
        "bases": joined.base_image.nunique(),
    }
    for name in ["F5", "F7"]:
        pred = p["se_pred_fusion_" + name]
        if not np.isfinite(pred).all():
            raise ValueError("Nonfinite prediction")
        result[name] = metrics(p.se_true, pred)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.root), indent=2))
