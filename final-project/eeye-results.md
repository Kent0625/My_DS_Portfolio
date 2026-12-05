# Does programming help once the CNN and MLP are present?

## Historical benchmark

Each value below was recalculated from a saved prediction vector, except ridge, which was refitted. All rows use the same 416 simulated sequences from two base images.

| Model on the original split | MAE (D) | RMSE (D) | Within 0.50 D |
| --- | ---: | ---: | ---: |
| Image-only CNN | 0.5532 | 0.7341 | 52.64% |
| Structured MLP, F5 | 1.4729 | 2.1681 | 35.82% |
| Structured MLP, F7 | 0.2549 | 0.3465 | 87.02% |
| CNN–MLP, F5 | 0.3163 | 0.4180 | 80.05% |
| CNN–MLP, F7 | 0.2528 | 0.3407 | 84.13% |
| Ridge, F5 | 1.4695 | 2.1670 | 37.98% |

The original F7 CNN–MLP checkpoint reproduced its prediction file within 0.000002 D. The F7 MLP has a higher within-tolerance rate. Its archived three-seed model summary reports 0.2365 D and 88.54%, while its saved single prediction vector yields the numbers above. This difference matters when comparing close models.

![Model comparison on the saved grouped test split](./research/figures/models.svg)

*The left panel measures error magnitude in diopters. The right counts sequences inside the half-diopter tolerance. Both use the same historical test rows.*

## Additional branch in the actual F7 network

The pretrained checkpoint has 272,513 learned parameters in the PyTorch graph, excluding running-statistic buffers. Adding a projection and one coefficient gives 272,770 weights. In all **21 checkpoint-adaptation runs**, validation selected epoch zero. Every selected model therefore gave **0.2528 D MAE and 84.13% within 0.50 D**. A zero coefficient made this a genuine option. Starting the fit from a strong checkpoint left little room for the added feature under this optimization budget.

In a separate experiment, all ordinary CNN and MLP weights trained from scratch. The two filter arms had identical weight counts and training budgets. The table shows the validation-selected test result after up to three epochs with 64 training sequences.

| End-to-end F7 model | Test MAE (D), mean ± seed SD | Within 0.50 D |
| --- | ---: | ---: |
| Matched random | 1.4305 ± 0.0659 | 37.98% |
| No branch | 1.4317 ± 0.0642 | 38.14% |
| Programmed | 1.4230 ± 0.0644 | 38.22% |

The mean paired programmed-minus-random difference was -0.0075 D. With only two historical test bases and a short training budget, this is a pilot estimate.

## First-layer weights before and after ten epochs

These rows use the actual Part 3 fusion architecture. He and Xavier initialize its first convolution conventionally. The programmed and matched variants change two filters in that layer. The fraction within 0.50 D measures regression agreement. The ± values are sample SDs over three seeds. The test column uses each run's best validation epoch.

| First convolution | Initial validation within 0.50 D | Epoch 10 validation within 0.50 D | Epoch 10 validation MAE (D) | Selected test MAE (D) |
| --- | ---: | ---: | ---: | ---: |
| He | 30.21% | 22.92% ± 10.97 pp | 1.4779 | 1.3164 ± 0.1183 |
| Xavier | 32.29% | 29.17% ± 21.27 pp | 1.3684 | 1.3192 ± 0.1491 |
| Matched random, trainable | 31.25% | 17.71% ± 12.63 pp | 1.8921 | 1.3572 ± 0.0439 |
| Programmed, trainable | 31.25% | 22.92% ± 12.63 pp | 1.3660 | 1.3590 ± 0.2498 |
| Matched random, fixed | 31.25% | 3.12% ± 3.12 pp | 2.5339 | 1.3653 ± 0.0648 |
| Programmed, fixed | 31.25% | 13.54% ± 7.22 pp | 1.6818 | 1.3477 ± 0.1047 |

![Ten epochs of training and validation on the actual CNN–MLP](./research/figures/epochs.svg)

*The bands show one sample SD across seeds. Training loss starts with the first optimization epoch. The validation curves include epoch zero. Each epoch sees only 64 training sequences. Each seed's validation set contains 32 sequences, so moving a single prediction across the tolerance changes its rate by 3.125 percentage points.*

The previous [compact-network comparison](./eeye_part3.ipynb) used a single image projection and a 32-unit regression head. Its reproduced epoch-ten validation MAE was 0.7810 D for He, 0.7764 D for Xavier and 0.7699 D for the programmed projection. See the [per-seed compact history](https://github.com/Kent0625/My_DS_Portfolio/blob/7d84ff504ab08a70d527655c535eab28bc466773/final-project/eeye_epochs.csv).

## Generalization across 14 bases

| Model and control | Programmed minus control MAE (D) | 95% base-bootstrap interval (D) | Bases favoring programmed |
| --- | ---: | ---: | ---: |
| F5 ridge vs none | -0.4910 | [-0.5543, -0.4252] | 14/14 |
| F5 ridge vs matched | -0.4848 | [-0.5436, -0.4229] | 14/14 |
| F7 fixed-encoder fusion vs none | +0.0186 | [+0.0049, +0.0329] | 4/14 |
| F7 fixed-encoder fusion vs matched | -0.0023 | [-0.0214, +0.0162] | 8/14 |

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

The 155 sequences in (−0.5, 0.5] D averaged 0.1287 D absolute error. The 33 sequences at or below −3 D averaged 0.5067 D. The aggregate score therefore hides a larger error in a less frequent target range. For the ten-epoch trainable programmed pilot, the three selected models had mean disagreement of 0.837 D per sequence and a Spearman correlation of 0.251 with ensemble absolute error. This is a descriptive uncertainty diagnostic.

## Runtime and deployment

![Archived error versus inference time](./research/figures/efficiency.svg)

*Historical model-family summaries use the capstone's recorded runtimes and aggregation rules. The independent laptop timing below uses the same warmed input protocol for both formats.*

The saved F7 graph exported to a 1,160,310-byte TorchScript file. It preserved predictions on every historical test sequence. With four CPU threads, median eager and serialized inference times were 19.06 and 18.41 ms per prepared five-frame sequence. Their 95th percentiles were 21.45 and 22.63 ms. Sixty warm timed calls per format exclude capture and preprocessing. Laptop load can affect these measurements. The Pi hotspot was unavailable for a device benchmark.

[Final report](./eeye-case-study.md) · [Run-level evidence](https://github.com/Kent0625/My_DS_Portfolio/blob/eeye-research-improvement-20261205/final-project/research/results.zip) · [Executed research notebook](./research/research_review.ipynb)
