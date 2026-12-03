"""Run from the directory containing E-Eye_Part3_CNN_MLP, passing its path."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def run(root, output):
    sim = root / "simulation_output1"
    data = pd.read_csv(sim / "data.csv").merge(
        pd.read_csv(root / "results1/splits.csv"), on=["instance_id", "base_image", "category", "se_diopters"],
        validate="one_to_one", how="outer", indicator=True)
    assert data["_merge"].eq("both").all()
    assert data.groupby("base_image").split.nunique().max() == 1
    fields = ["pupil_diameter_mm_mean", "pupil_diameter_mm_var", "brightness_mean",
              "brightness_var", "working_distance_mm_mean"]
    # A hand-designed spatial neuron subtracts top-half brightness from bottom-half brightness.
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

    rows = []
    methods = ["F5", "Hand-designed", "Random 7", "Random 19", "Random 43"]
    assert data.instance_id.is_unique and data.base_image.nunique() == 14
    for base in sorted(data.base_image.unique()):
        held = data.base_image.eq(base)
        for i, method in enumerate(methods):
            x = data[fields].to_numpy()
            if i:
                x = np.column_stack((x, features[:, i - 1]))
            model = make_pipeline(StandardScaler(), Ridge(alpha=1))
            model.fit(x[~held], data.se_diopters[~held])
            error = abs(model.predict(x[held]) - data.se_diopters[held])
            rows.append(dict(base_image=base, method=method, sequences=len(error),
                             mae_D=error.mean(), within_half_pct=100 * (error <= .5).mean()))
    results = pd.DataFrame(rows)
    assert results.groupby("method").sequences.sum().eq(len(data)).all()
    results.to_csv(output, index=False)
    print(results.groupby("method")[["mae_D","within_half_pct"]].mean())
    for metric in ["mae_D", "within_half_pct"]:
        table = results.pivot(index="base_image", columns="method", values=metric)
        delta = table["Hand-designed"] - table["F5"]
        print(metric, "lower/tied/higher", (delta < 0).sum(), (delta == 0).sum(), (delta > 0).sum(),
              "range of differences", delta.min(), delta.max())

if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
