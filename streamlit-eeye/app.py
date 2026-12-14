import json
from pathlib import Path

import cv2
import streamlit as st
import numpy as np
import pandas as pd
import torch

st.set_page_config(page_title="E-Eye model comparison", layout="wide")

ROOT = Path(__file__).parent
torch.set_num_threads(2)
@st.cache_resource
def load_models():
    return (torch.jit.load(str(ROOT / "fusion.ts")).eval(),
            torch.jit.load(str(ROOT / "programmed.ts")).eval())

baseline, programmed = load_models()
config = json.loads((ROOT / "preprocessing.json").read_text())
saved = pd.read_csv(ROOT / "saved_results.csv")


def predict(files, *measurements):
    if not files or len(files) != 5:
        raise ValueError("Upload exactly five frames from one recording.")
    values = np.asarray(measurements, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Enter all seven measurements.")
    if (values[[0, 1, 2, 3, 4, 6]] < 0).any():
        raise ValueError("Diameter, brightness, distance and variances must be nonnegative.")
    crops, small, previews = [], [], []
    for filename in files:
        frame = cv2.imdecode(np.frombuffer(filename.getvalue(), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if frame is None or frame.shape != (320, 320):
            raise ValueError("Use the original 320 Ã— 320 simulator frames for this validated pipeline.")
        crops.append(cv2.resize(frame[20:300, 20:300], (96, 96), interpolation=cv2.INTER_AREA))
        small.append(cv2.resize(frame, (16, 16), interpolation=cv2.INTER_AREA))
        previews.append(frame)
    values[[1, 3, 6]] = np.log1p(values[[1, 3, 6]])
    features = torch.tensor((values - config["mean"]) / config["std"], dtype=torch.float32)[None]
    images = torch.tensor(np.array(crops), dtype=torch.float32)[None] / 255
    pixels = torch.tensor(np.mean(small, axis=0).reshape(1, 256) / 255, dtype=torch.float32)
    with torch.inference_mode():
        first = baseline(images, features).item()
        second = programmed(images, features, pixels).item()
    return previews, pd.DataFrame({
        "Model": ["Original F7 CNNâ€“MLP", "F7 CNNâ€“MLP + programmed filter"],
        "Predicted SE (D)": [first, second],
    }), f"Difference between predictions: {abs(first-second):.6f} D"



st.title("E-Eye model comparison")
st.write("Compare the exported CNN–MLP and programmed-filter model on five simulator frames.")
st.info("Experimental simulator results. Device and clinical performance remain unverified.")
st.caption("Validation selected a zero contribution from the extra filter. These two saved models therefore produce matching predictions.")
live, archive = st.tabs(["Run models", "Saved test results"])
with live:
    files = st.file_uploader("Five original 320 × 320 simulator frames", type=["png", "jpg", "jpeg"], accept_multiple_files=True)
    st.write("Enter the matching seven measurements from the recording's data.csv row.")
    columns = st.columns(2)
    values = [columns[i % 2].number_input(name, value=None, format="%.6f") for i, name in enumerate(config["fields"])]
    if st.button("Compare predictions", type="primary"):
        try:
            frames, table, difference = predict(files, *values)
            st.image(frames, width=140)
            st.dataframe(table, hide_index=True)
            st.write(difference)
        except (ValueError, TypeError) as error:
            st.error(str(error))
with archive:
    st.write("Historical predictions on 416 simulated test sequences.")
    st.dataframe(saved, hide_index=True)
st.markdown("[Read the study](https://kent0625.github.io/My_DS_Portfolio/eeye-case-study/)")
