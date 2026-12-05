# E-Eye final report · Does a programmed optical cue improve refractive-error estimation?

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

[Research code and reproduction commands](https://github.com/Kent0625/My_DS_Portfolio/blob/eeye-research-improvement-20261205/final-project/research/README.md) · [Download numeric results](https://github.com/Kent0625/My_DS_Portfolio/blob/eeye-research-improvement-20261205/final-project/research/results.zip) · [Sources and frameworks](https://github.com/Kent0625/My_DS_Portfolio/blob/eeye-research-improvement-20261205/final-project/research/LITERATURE.md) · [Original capstone analysis](./eeye_part3.ipynb)

OpenAI Codex assisted with auditing, implementation, execution, statistical analysis, figures and drafting. The numerical filters were explicitly designed for E-Eye's simulated geometry.
