"""Run from the directory containing E-Eye_Part3_CNN_MLP, passing its path."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def run(root):
    sim = root / "simulation_output1"
    data = pd.read_csv(sim / "data.csv").merge(
        pd.read_csv(root / "results1/splits.csv"), on=["instance_id", "base_image", "category", "se_diopters"],
        validate="one_to_one", how="outer", indicator=True)
    assert data["_merge"].eq("both").all()
    assert data.groupby("base_image").split.nunique().max() == 1
    train = data.split.eq("train")
    test = data.split.eq("test")
    fields = ["pupil_diameter_mm_mean", "pupil_diameter_mm_var", "brightness_mean",
              "brightness_var", "working_distance_mm_mean"]
    # A fixed spatial neuron subtracts top-half brightness from bottom-half brightness.
    kernel = np.ones((16, 16))
    kernel[:8] = -1
    weights = [kernel]
    for seed in (7, 19, 43):
        random = np.random.default_rng(seed).normal(size=kernel.shape)
        weights.append(random - random.mean())
    filters = np.stack([w / np.linalg.norm(w) for w in weights])
    features = []
    for files in data.frame_files:
        sequence = []
        for name in files.split(";"):
            frame = cv2.imread(str(sim / name), cv2.IMREAD_GRAYSCALE)
            if frame is None:
                raise ValueError(f"Missing frame {name}")
            sequence.append(cv2.resize(frame, (16, 16), interpolation=cv2.INTER_AREA))
        assert len(sequence) == 5
        features.append(np.einsum("ij,kij->k", np.mean(sequence, axis=0), filters))
    features = np.array(features)
    print(data.groupby("split").agg(sequences=("instance_id","size"), bases=("base_image","nunique")))
    for i, method in enumerate(["F5 only", "F5 + programmed", "F5 + random 7", "F5 + random 19", "F5 + random 43"]):
        x = data[fields].to_numpy()
        if i:
            x = np.column_stack((x, features[:, i-1]))
        fit = make_pipeline(StandardScaler(), Ridge(alpha=1)).fit(x[train], data.se_diopters[train])
        errors = abs(fit.predict(x[test]) - data.se_diopters[test])
        print(method, "MAE", round(errors.mean(), 4), "within 0.50 D (%)", round(100 * (errors <= .5).mean(), 2))
    ref = pd.read_csv(root / "results1/fusion_test_predictions.csv").merge(
        data.loc[test, ["instance_id", "se_diopters"]], on="instance_id", how="outer", validate="one_to_one")
    assert np.allclose(ref.se_true, ref.se_diopters)
    for f in ("F5", "F7"):
        print("Saved fusion", f, "MAE", abs(ref["se_pred_fusion_"+f]-ref.se_true).mean())

if __name__ == "__main__":
    run(Path(sys.argv[1]))
