# What improved on the held-out base images?

| Method | Test MAE (D) | Within 0.50 D |
| --- | ---: | ---: |
| Five structured features alone | 1.4695 | 37.98% |
| **Five features + programmed weights (hand-designed image filter)** | 0.9403 | 32.69% |
| Five features plus random filter (range across three seeds) | 1.4685–1.4726 | 34.13–37.98% |
| Saved SimpleCNN + MLP, five features | 0.3163 | 80.05% |
| Saved SimpleCNN + MLP, seven features including crescent slope | 0.2528 | 84.13% |

## Phase narrative

Adding the written filter lowered MAE by 0.5292 D. Adding a random filter produced almost the same MAE as the five features alone. That supports the choice of a vertical brightness pattern for this simulator. The fraction within half a diopter fell by 5.29 percentage points, however. A lower average error can coexist with fewer predictions inside a fixed tolerance.

The filter design and ridge penalty were held fixed across comparisons. The three seeds test sensitivity to random filter choice. They do not represent a hyperparameter search. The seven-feature fusion model, which includes crescent-slope measurements, had the lowest MAE and the highest half-diopter accuracy.

## Challenge and possible improvement

All 416 test sequences come from two base images, and the simulator explicitly renders the crescent cue. A follow-up could add the written feature to the full fusion model, choose settings on validation images, and compare with the unchanged fusion model on additional held-out base eyes. Device recordings paired with independent reference measurements would address transfer to real eyes.


## Filter provenance and expanded held-out test

The filter is **hand-designed and implemented in LLM-assisted code**. Its definition is explicit: start with a 16 × 16 array of ones, set the upper eight rows to −1, and normalize to unit Euclidean norm. That gives upper weights of −1/16 and lower weights of +1/16. The original implementation provides no separate experiment in which an LLM independently discovered these weights.

We retained the original five structured features, ridge penalty of 1, three random-filter seeds (7, 19, 43), resize procedure and tolerance. In each of 14 folds, every sequence derived from one base image was held out. Standardization and the regression readout were fit on the other 13 bases only. Each of the 3,000 sequences was scored once per method. The table gives each base image equal weight.

| Input to ridge regression | Mean MAE (D) | Mean within 0.50 D |
| --- | ---: | ---: |
| Structured features alone | 1.544 | 35.28% |
| **Structured features + programmed weights (hand-designed image filter)** | 1.053 | 29.52% |
| Structured plus random filter, seed 7 | 1.542 | 34.60% |
| Structured plus random filter, seed 19 | 1.535 | 32.79% |
| Structured plus random filter, seed 43 | 1.541 | 35.26% |

Against the structured baseline, the hand-designed filter reduced MAE on **all 14 base images**. Its per-base reduction ranged from 0.243 to 0.677 D. Half-diopter accuracy fell on 12 bases, tied on one and rose on one. The effect on average error therefore extends beyond the original two test bases, while the tolerance trade-off persists.

This retrospective check expands held-out coverage within the existing simulator corpus. The original two-base results were already known when the check was planned. Independent acquisition of additional base images would provide a prospective test. The saved CNN–MLP scores belong to the original split. A paired CNN–MLP comparison with and without this filter, followed by independent device recordings with reference measurements, remains future work.

[Per-base results (CSV)](https://github.com/Kent0625/My_DS_Portfolio/blob/main/final-project/eeye_grouped_results.csv) · [Reproduction script](https://github.com/Kent0625/My_DS_Portfolio/blob/main/final-project/eeye_grouped_comparison.py).

## Does the starting weight pattern still matter after ten epochs?

This experiment trains a small fusion network on 2,138 simulated sequences and evaluates the same 446 validation sequences from two separate base images after each epoch. A trainable linear image filter receives the mean of five 16 × 16 grayscale frames. Its output joins the five standardized measurements in a 32-unit ReLU regression head. We change only the starting image weights. The head initialization and batch order are paired across methods for seeds 7, 19 and 43. All weights train with Adam (0.001), batch size 32, and mean absolute error loss.

| Image-filter initialization | Initial validation accuracy | Validation accuracy after 10 epochs | Final validation loss (MAE) |
| --- | ---: | ---: | ---: |
| He normal | 34.90% | 43.72% ± 0.45 pp | 0.781 D |
| Xavier normal | 34.90% | 44.25% ± 0.72 pp | 0.776 D |
| Hand-designed programmed weights | 34.68% | 43.57% ± 1.91 pp | 0.770 D |

Accuracy counts estimates within 0.50 D of the simulated target. Values are means across three seeds. The ± values and shaded bands show one sample standard deviation across seeds. Epoch zero is before the first optimizer update.

![Validation accuracy and mean absolute error by epoch for He, Xavier, and the hand-designed initialization](./eeye-epochs.svg)

**Conclusion.** The programmed filter had the lowest average final error, by 0.006 D versus Xavier, while Xavier had the highest half-diopter accuracy, by 0.67 percentage points versus the programmed filter. These gaps are small relative to seed variation. The programmed pattern encoded a useful feature in the earlier fixed-filter experiment, but this ten-epoch comparison gives no clear overall advantage for using it as an initialization in this compact network. This experiment leaves the original full CNN–MLP comparison open.

[Per-seed epoch results](https://github.com/Kent0625/My_DS_Portfolio/blob/main/final-project/eeye_epochs.csv) · [Training script](https://github.com/Kent0625/My_DS_Portfolio/blob/main/final-project/eeye_epochs.py).

## Weekly submission record

This phase narrative is reconstructed from the project artifacts. The group still needs to record the week or meeting date, contributors, discussion and decisions, and complete its Phase 4 peer evaluation using the course process.
