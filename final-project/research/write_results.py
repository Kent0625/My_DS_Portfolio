"""Generate Results Summary and both results chapters from saved numeric evidence."""
from pathlib import Path
import json
import pandas as pd

root=Path(__file__).resolve().parent
out=root/"outputs"
url="https://github.com/Kent0625/My_DS_Portfolio/blob/eeye-research-improvement-20261205/final-project/research"
def load(name):return pd.read_csv(out/name)
def table(header,rows):
    return "\n".join(["| "+" | ".join(header)+" |","| "+" | ".join(["---"]+["---:"]*(len(header)-1))+" |",
        *["| "+" | ".join(str(v) for v in row)+" |" for row in rows]])
def save(path,content):
    destination=root/path
    if path.startswith("phases/") and not (root/"phases").exists():
        destination=root.parent/Path(path).name
    destination.write_text(content.strip()+"\n",encoding="utf8")
names={"continued":"No new branch","none":"No branch","matched":"Matched random","programmed":"Programmed",
       "he":"He","xavier":"Xavier","matched_train":"Matched random, trainable","matched_fixed":"Matched random, fixed",
       "written_train":"Programmed, trainable","written_fixed":"Programmed, fixed"}
historic=load("historical.csv")
aliases={"se_pred_cnn":"Image-only CNN","se_pred_mlp_F5":"Structured MLP, F5","se_pred_mlp_F7":"Structured MLP, F7",
         "se_pred_fusion_F5":"CNN–MLP, F5","se_pred_fusion_F7":"CNN–MLP, F7","ridge_F5":"Ridge, F5"}
historical=table(["Model on the original split","MAE (D)","RMSE (D)","Within 0.50 D"],[
    [aliases[r.method],f"{r.mae:.4f}",f"{r.rmse:.4f}",f"{r.within_50:.2f}%"] for r in historic.itertuples()])
joint=load("joint.csv").groupby("method")
jointtab=table(["End-to-end F7 model","Test MAE (D), mean ± seed SD","Within 0.50 D"],[
    [names[k],f"{v.mae.mean():.4f} ± {v.mae.std():.4f}",f"{v.within_50.mean():.2f}%"] for k,v in joint])
epochs=load("ten/pilot_epochs.csv");tests=load("ten/pilot.csv")
assert len(tests)==18 and len(epochs)==198 and len(load("joint.csv"))==9
rows=[]
for kind in ["he","xavier","matched_train","written_train","matched_fixed","written_fixed"]:
    block=epochs[epochs.method==kind];start=block[block.epoch==0];final=block[block.epoch==10]
    t=tests.loc[tests.method==kind,"mae"]
    rows.append([names[kind],f"{start.within_50.mean():.2f}%",f"{final.within_50.mean():.2f}% ± {final.within_50.std():.2f} pp",
                 f"{final.mae.mean():.4f}",f"{t.mean():.4f} ± {t.std():.4f}"])
epoch_table=table(["First convolution","Initial validation within 0.50 D","Epoch 10 validation within 0.50 D","Epoch 10 validation MAE (D)","Selected test MAE (D)"],rows)
paired=load("paired.csv").query("metric=='mae'")
paired_table=table(["Model and control","Programmed minus control MAE (D)","95% base-bootstrap interval (D)","Bases favoring programmed"],[
    [("F5 ridge" if r.design=="ridge" else "F7 fixed-encoder fusion")+" vs "+r.comparison.split("minus ")[1],f"{r.difference:+.4f}",f"[{r.ci025:+.4f}, {r.ci975:+.4f}]",f"{r.negative}/14"] for r in paired.itertuples()])
benchmark=json.loads((out/"benchmark.json").read_text())
ensemble=load("ensemble.csv")
en=ensemble[ensemble.method=="written_train"].iloc[0]
joint_diff=joint.mae.mean()["programmed"]-joint.mae.mean()["matched"]
phase4=f"""# Does programming help once the CNN and MLP are present?

## Historical benchmark

Each value below was recalculated from a saved prediction vector, except ridge, which was refitted. All rows use the same 416 simulated sequences from two base images.

{historical}

The original F7 CNN–MLP checkpoint reproduced its prediction file within 0.000002 D. The F7 MLP has a higher within-tolerance rate. Its archived three-seed model summary reports 0.2365 D and 88.54%, while its saved single prediction vector yields the numbers above. This difference matters when comparing close models.

![Model comparison on the saved grouped test split](./research/figures/models.svg)

*The left panel measures error magnitude in diopters. The right counts sequences inside the half-diopter tolerance. Both use the same historical test rows.*

## Additional branch in the actual F7 network

The pretrained checkpoint has 272,513 learned parameters in the PyTorch graph, excluding running-statistic buffers. Adding a projection and one coefficient gives 272,770 weights. In all **21 checkpoint-adaptation runs**, validation selected epoch zero. Every selected model therefore gave **0.2528 D MAE and 84.13% within 0.50 D**. A zero coefficient made this a genuine option. Starting the fit from a strong checkpoint left little room for the added feature under this optimization budget.

In a separate experiment, all ordinary CNN and MLP weights trained from scratch. The two filter arms had identical weight counts and training budgets. The table shows the validation-selected test result after up to three epochs with 64 training sequences.

{jointtab}

The mean paired programmed-minus-random difference was {joint_diff:+.4f} D. With only two historical test bases and a short training budget, this is a pilot estimate.

## First-layer weights before and after ten epochs

These rows use the actual Part 3 fusion architecture. He and Xavier initialize its first convolution conventionally. The programmed and matched variants change two filters in that layer. The fraction within 0.50 D measures regression agreement. The ± values are sample SDs over three seeds. The test column uses each run's best validation epoch.

{epoch_table}

![Ten epochs of training and validation on the actual CNN–MLP](./research/figures/epochs.svg)

*The bands show one sample SD across seeds. Training loss starts with the first optimization epoch. The validation curves include epoch zero. Each epoch sees only 64 training sequences. Each seed's validation set contains 32 sequences, so moving a single prediction across the tolerance changes its rate by 3.125 percentage points.*

The previous [compact-network comparison](./eeye_part3.ipynb) used a single image projection and a 32-unit regression head. Its reproduced epoch-ten validation MAE was 0.7810 D for He, 0.7764 D for Xavier and 0.7699 D for the programmed projection. See the [per-seed compact history](https://github.com/Kent0625/My_DS_Portfolio/blob/7d84ff504ab08a70d527655c535eab28bc466773/final-project/eeye_epochs.csv).

## Generalization across 14 bases

{paired_table}

For F5 ridge the programmed projection reduced mean MAE from **1.5438 to 1.0527 D**, but the fraction within 0.50 D fell from **35.28% to 29.52%**. For fresh F7 fusion with a fixed random CNN encoder, no branch, matched random and programmed branches achieved **0.3736, 0.3945 and 0.3923 D**, respectively. Their half-diopter rates were **74.24%, 71.34% and 72.00%**. The programmed-minus-random interval spans zero. This experiment gives no consistent incremental advantage over a matched random branch.

![Per-base paired comparisons for ridge and F7 fusion](./research/figures/folds.svg)

*Each point averages three seeds on one excluded base. Intervals in the table resample paired base-level differences 10,000 times after averaging seeds. Overlapping training sets and unknown participant linkage limit population inference. The archived metrics distinguish between-fold SD from mean within-fold seed SD.*

## Sample efficiency

![Learning curves for nested sequence and source-base subsets](./research/figures/size.svg)

*Ridge uses 14 held-out bases and varies either the number of sequences or the number of training bases. F7 fusion varies training sequences on the same two outer bases at all five fractions. Bands show between-base SD after seed averaging. The two-base band is descriptive.*

At 10% of available sequences in the F7 experiment, the no-branch and programmed arms scored 1.0762 and 1.0561 D. At 25%, they scored 0.6327 and 0.6559 D. At 100%, they scored 0.3292 and 0.3481 D on these same two bases. The ordering changes with the budget.

## Robustness, errors and disagreement

![Predictions, residuals, perturbations and errors across target ranges](./research/figures/diagnostics.svg)

*The F7 trained checkpoint uses its original structured features for every image-channel perturbation. Residuals are prediction minus simulated target. DN denotes grayscale digital levels.*

A 15% gain increase moved MAE from 0.2528 to 0.2851 D. A one-pixel Gaussian blur moved it to 0.2964 D. The gain and three-pixel shift follow the capstone augmentation envelope. Noise SD of 0.9 grayscale levels follows the generator. Blur is an illustrative sensitivity level. These tests do not simulate the joint effect on separately extracted structured features. Distance remained fixed at 225 mm.

The 155 sequences in (−0.5, 0.5] D averaged 0.1287 D absolute error. The 33 sequences at or below −3 D averaged 0.5067 D. The aggregate score therefore hides a larger error in a less frequent target range. For the ten-epoch trainable programmed pilot, the three selected models had mean disagreement of {en.mean_disagreement_D:.3f} D per sequence and a Spearman correlation of {en.rank_corr_abs_error:.3f} with ensemble absolute error. This is a descriptive uncertainty diagnostic.

## Runtime and deployment

![Archived error versus inference time](./research/figures/efficiency.svg)

*Historical model-family summaries use the capstone's recorded runtimes and aggregation rules. The independent laptop timing below uses the same warmed input protocol for both formats.*

The saved F7 graph exported to a {benchmark['bytes']:,}-byte TorchScript file. It preserved predictions on every historical test sequence. With four CPU threads, median eager and serialized inference times were {benchmark['eager']['median_ms']:.2f} and {benchmark['torchscript']['median_ms']:.2f} ms per prepared five-frame sequence. Their 95th percentiles were {benchmark['eager']['p95_ms']:.2f} and {benchmark['torchscript']['p95_ms']:.2f} ms. Sixty warm timed calls per format exclude capture and preprocessing. Laptop load can affect these measurements. The Pi hotspot was unavailable for a device benchmark.

[Final report](./eeye-case-study.md) · [Run-level evidence]({url}/results.zip) · [Executed research notebook](./research/research_review.ipynb)
"""
    # end of phase narrative
save("phases/eeye-results.md",phase4)
save("RESULTS_SUMMARY.md",phase4.replace("./research/figures/","figures/").replace("./research/research_review.ipynb","research_review.ipynb").replace("./eeye_","../eeye_").replace("./eeye-case-study.md","../eeye-case-study.md"))
save("phases/eeye-case-study.md",f"""# E-Eye final report · Does a programmed optical cue improve refractive-error estimation?

## Problem and objective

E-Eye estimates spherical equivalent in diopters from five eye frames and structured measurements. A vertical luminance gradient carries information in eccentric photorefraction, but its calibration varies. We asked whether explicitly writing a gradient pattern into the capstone model improves simulated prediction error, agreement within 0.50 D or learning with limited examples. [Photorefraction calibration study](https://doi.org/10.1364/JOSAA.30.000923)

## Data and methodology

The simulator generated 3,000 labeled sequences on 14 source images. It draws diameter and brightness statistics from 59 real measurement rows. SE is assigned by the simulator and controls the rendered crescent. The learned reference is the original Part 3 SimpleCNN–MLP, which combines a temporal average of frame embeddings with five structured features or seven including gradient slope. Models predict a continuous value. The primary metric is MAE, the average absolute difference from assigned SE.

We compared a fixed 16 × 16 brightness mask with equal-norm random controls, inserted those branches into the real fusion graph, and separately initialized two actual convolution channels with programmed 3 × 3 filters. Paired seeds, training-only scaling and grouped validation controlled model selection. A 14-base cross-validation experiment also fit fresh fusion layers on a common fixed random encoder without importing a checkpoint trained on any held-out base.

## Findings and reflection

| Question | Evidence |
| --- | --- |
| Can one written feature recover a simulated cue? | F5 ridge MAE fell on all 14 bases, from 1.5438 D to 1.0527 D on average. Within 0.50 D fell from 35.28% to 29.52%. |
| Does it improve the trained Part 3 network? | Every validation-selected continuation retained epoch zero. F7 remained at 0.2528 D and 84.13% within 0.50 D. |
| Does it improve grouped F7 fusion? | Mean MAE was 0.3736 D with no extra branch, 0.3945 D with a random branch and 0.3923 D with the programmed branch. |
| Does it establish better initialization or sample efficiency? | The small-data ordering varied with training fraction. The ten-epoch and joint-training pilots document seed variation and validation selection. The available evidence does not establish a reliable advantage. |

![Paired simulator-base errors for a structured model and a fusion model](./research/figures/folds.svg)

*Mean error per held-out base after averaging three seeds. Ridge benefits from the programmed cue, while the F7 model already receives measured slope.*

The distinction between supplying an informative feature and improving an existing model changed the conclusion. When the baseline lacks slope, writing the vertical contrast into the model reduces large errors. Once the model sees slope and image features, the incremental effect is small or unfavorable. The half-diopter measure and MAE answer different practical questions. An evaluation based on either one alone would obscure that trade-off.

## Limitations and reproducibility

The historical test contains two previously examined source images. All 14 cross-validation bases share the simulator and its label-generation mechanism. Device recordings with verified same-visit reference measurements, documented calibration and participant-level separation are needed to establish real-world value. Laptop timing establishes feasibility of running the saved graph on that CPU. Raspberry Pi latency and clinical effectiveness remain unverified.

[Proposal](./eeye-proposal.md) · [Data audit](./eeye-data.md) · [Architecture and training](./eeye-design.md) · [Detailed results, ten-epoch table and figures](./eeye-results.md) · [Executed analysis notebook](./research/research_review.ipynb)

[Research code and reproduction commands]({url}/README.md) · [Download numeric results]({url}/results.zip) · [Sources and frameworks]({url}/LITERATURE.md) · [Original capstone analysis](./eeye_part3.ipynb)

OpenAI Codex assisted with auditing, implementation, execution, statistical analysis, figures and drafting. The numerical filters were explicitly designed for E-Eye's simulated geometry.
""")
