"""Compare the preselected float export with dynamically quantized linear layers."""

import argparse
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn

from data import load_corpus, descriptors
from model import Regressor
from run import latency, metrics


def bench(root, folder):
    torch.set_num_threads(1)
    m = json.loads((folder / "manifest.json").read_text())
    d = load_corpus(root, "companion")
    if m["fingerprint"] != d.fingerprint:
        raise ValueError("Corpus mismatch")
    te = m["splits"][m["export"]["fold"]]["test"]
    graph = torch.jit.load(str(folder / "fusion_cpu.pt")).eval()
    full = Regressor(
        "program_fixed", m["export"]["seed"], torch.zeros(7), torch.ones(7)
    )
    full.load_state_dict(graph.state_dict())
    full.eval()
    quant = torch.ao.quantization.quantize_dynamic(full, {nn.Linear}, dtype=torch.qint8)
    args = (d.frames[te[:1]], d.features[te[:1]])
    path = (
        root
        / "hybrid_data"
        / pd.read_csv(root / "hybrid_data/metadata.csv").path.iloc[te[0]]
    )
    rows = []
    with torch.inference_mode():
        for name, net in [("float32", graph), ("dynamic_linear_int8", quant)]:
            compiled = (
                net
                if name == "float32"
                else torch.jit.trace(net, tuple(torch.zeros_like(t) for t in args))
            )
            buffer = BytesIO()
            torch.jit.save(compiled, buffer)
            p = torch.cat(
                [compiled(d.frames[i : i + 1], d.features[i : i + 1]) for i in te]
            ).numpy()

            def pipeline():
                with Image.open(path) as im:
                    gray = np.array(
                        im.convert("L").resize((16, 16), Image.Resampling.BOX)
                    )
                images = (
                    torch.tensor(gray, dtype=torch.float32).reshape(1, 1, 1, 16, 16)
                    / 255
                )
                return compiled(images, descriptors(images))

            rows.append(
                dict(
                    format=name,
                    backend=torch.backends.quantized.engine,
                    fold=m["export"]["fold"],
                    seed=m["export"]["seed"],
                    bytes=len(buffer.getvalue()),
                    forward_ms=latency(lambda: compiled(*args)),
                    warm_file_to_prediction_ms=latency(pipeline),
                    **metrics(d.target[te].numpy(), p),
                )
            )
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("folder", type=Path)
    ap.add_argument("output", type=Path)
    a = ap.parse_args()
    pd.DataFrame(bench(a.root, a.folder)).to_csv(a.output, index=False)
