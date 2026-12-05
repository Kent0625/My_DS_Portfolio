"""Create and execute the public, numerical review notebook from this directory."""
from pathlib import Path
import nbformat as nb
from nbclient import NotebookClient

root=Path(__file__).resolve().parent
m,c=nb.v4.new_markdown_cell,nb.v4.new_code_cell
cells=[m("""# Testing programmed weights in the E-Eye CNN–MLP

Deep Learning Final Project · 5 December 2026

## Overview

The capstone estimates spherical equivalent from five simulated eye frames and structured measurements. This notebook uses the public numerical bundle to ask whether an explicit brightness-gradient pattern helps the actual fusion network."""),
m("""## 1. Check the evaluation units

All frames in a sequence share one target. Counting base images alongside sequences shows how much independent source variation each split contains."""),
c("""from pathlib import Path
from zipfile import ZipFile
import pandas as pd

bundle = Path("results.zip")
def table(name):
    with ZipFile(bundle) as archive, archive.open(name) as stream:
        return pd.read_csv(stream)

split = table("splits.csv")
assert split.groupby("base_image").split.nunique().eq(1).all()
print(split.groupby("split").agg(sequences=("instance_id", "size"), bases=("base_image", "nunique")).to_string())"""),
m("""### Interpretation

The 416 historical test sequences come from just two base images. Sequence-level scores describe predictions on those textures. Generalization to a new source needs a base-level comparison."""),
m("""## 2. Compare the same network with different image priors

In one experiment the actual trained F7 checkpoint receives a new scalar branch. In a second experiment the CNN and MLP train together from scratch for three epochs on 64 sequences. Each arm uses the same starting backbone or paired initialization, data and model-selection rule."""),
c("""for file in ["fusion.csv", "joint.csv"]:
    fits = table(file)
    print(file)
    print(fits.groupby("method").agg(MAE_D=("mae", "mean"),
          within_half_pct=("within_50", "mean"), selected_epoch_mean=("best_epoch", "mean")).round(4).to_string())"""),
m("""### Interpretation

Every checkpoint adaptation chose epoch zero. A zero coefficient leaves the original output unchanged. The small end-to-end experiment answers a different question because it lets the image and structured branches change together."""),
m("""## 3. Compare first-layer initializations by epoch

Here the intervention is inside the first convolution. Compare the two programmed channels with the matched random pair, then check the whole-layer He and Xavier baselines."""),
c("""history = table("ten/pilot_epochs.csv")
start = history.query("epoch == 0").groupby("method").within_50.mean()
end = history.query("epoch == 10").groupby("method").agg(
    final_within_pct=("within_50", "mean"), seed_sd_pp=("within_50", "std"), final_val_mae_D=("mae", "mean"))
print(end.join(start.rename("initial_within_pct")).round(3).to_string())"""),
m("""### Interpretation

The percentage counts validation predictions within 0.50 D. Each seed sees the same 32 validation sequences. The band in the figure shows seed variability. The test uses a validation-selected checkpoint, which can be an earlier epoch.

![Training MAE, validation MAE and within-tolerance rate](figures/epochs.svg)"""),
m("""## 4. Pair the differences by base image

First average repeated seeds within a held-out base. Then compare the programmed method with its control on each base. Negative MAE differences favor the programmed weights."""),
c("""paired = table("paired.csv").query("metric == 'mae'")
print(paired[["design", "comparison", "bases", "difference", "ci025", "ci975"]].round(4).to_string(index=False))"""),
m("""### Interpretation

The fixed feature consistently reduced mean error in F5 ridge. In the grouped F7 fusion experiment the programmed and matched random branches had similar mean errors, and the no-branch model had a lower mean error. The intervals describe resampled simulator bases.

![Per-base error in two experimental designs](figures/folds.svg)"""),
m("""## Conclusion

A vertical contrast mask captures a deliberately rendered cue. Its value depends on what the model already knows. The results support it as an interpretable feature in a limited structured model and provide no consistent evidence for a general advantage inside Part 3 fusion. Real-device benefit requires independent, reference-linked captures.

OpenAI Codex assisted with code, execution, analysis, figures and drafting. See the [research audit](https://github.com/Kent0625/My_DS_Portfolio/blob/eeye-research-improvement-20261205/final-project/research/RESEARCH_AUDIT.md) for provenance.""")]
book=nb.v4.new_notebook(cells=cells,metadata={"kernelspec":{"name":"python3","display_name":"Python 3","language":"python"}})
NotebookClient(book,timeout=90,kernel_name="python3",resources={"metadata":{"path":str(root)}}).execute()
nb.validate(book)
nb.write(book,root/"research_review.ipynb")
