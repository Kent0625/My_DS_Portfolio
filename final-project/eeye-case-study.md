# Does weight-space programming help E-Eye estimate refractive error?

E-Eye’s simulator renders the bright crescent on different sides of the pupil depending on refractive direction. If this optical cue carries information beyond the capstone’s five structured measurements, a neuron with positive weights below the image center and negative weights above it should reduce error more than an equally sized random neuron. The experiment writes those image weights directly and learns only the downstream regression coefficients.

[Open the capstone experiment notebook](./eeye_part3.ipynb).

## Objectives

Measure the contribution of a written crescent filter against structured features alone, random filters, and the capstone’s deep learning benchmark. Compare MAE and half-diopter accuracy on the same held-out sequences.

## Methodology

The capstone’s `E-Eye_Part3_CNN_MLP.ipynb` combines an image branch with a structured-feature branch to estimate spherical equivalent in diopters (D). Its `GROUNDED_DATA.csv` contains 59 measurement rows and has no spherical-equivalent target column. The labeled experiment uses `simulation_output1/data.csv` and its 15,000 generated frames. The saved split assigns 10 base images to training (2,138 sequences), two to validation (446), and two to testing (416).

To test a directly written image weight pattern, we resized each frame to 16 × 16 and assigned positive weights to its bottom half and negative weights to its top half. The simulator encodes refractive direction through crescent brightness. We averaged the filter response over five frames and added it to the five capstone features (working distance, pupil diameter mean and variance, and brightness mean and variance). Each comparison used the same training-only standardization and ridge regression. Three random filters were centered and scaled to the same norm. The full CNN–MLP rows below use the capstone’s saved test predictions.

## Held-out results

| Method | Test MAE (D) | Within 0.50 D |
| --- | ---: | ---: |
| Five structured features alone | 1.4695 | 37.98% |
| Five features plus written image filter | 0.9403 | 32.69% |
| Five features plus random filter (range across three seeds) | 1.4685–1.4726 | 34.13–37.98% |
| Saved SimpleCNN + MLP, five features | 0.3163 | 80.05% |
| Saved SimpleCNN + MLP, seven features including crescent slope | 0.2528 | 84.13% |

## Conclusion and reflection

**The programmed weights capture a useful cue in the simulator.** They reduced mean absolute error by about 36% relative to the five measurements alone and outperformed all three random filters on that metric. The half-diopter hit rate fell by 5.29 percentage points. The comparison therefore supports using the filter as an interpretable feature. Whether adding it to the full CNN–MLP improves that model remains an open question. The simulator explicitly renders the cue, and only two base images contributed to the test set.

For E-Eye, this result justifies testing the filter as an additional input to the fusion model. It also illustrates why reporting both error magnitude and threshold accuracy matters for a screening-oriented project.

## Presentation outline

1. **Problem.** Show how the bright crescent varies across E-Eye’s simulated pupil images.
2. **Experiment.** Draw the positive and negative halves of the written filter. Explain why the random controls have the same norm.
3. **Evidence.** Present the held-out results table and the opposing changes in MAE and half-diopter accuracy.
4. **Takeaway.** The filter captures a simulated optical cue. The seven-feature CNN–MLP remains the strongest benchmark. Testing a hybrid on independent device recordings is the next research question.

## References and code repository

- E-Eye capstone, Part 3. Source materials are `E-Eye_Part3_CNN_MLP.ipynb`, `GROUNDED_DATA.csv`, the simulation output, and the saved split and prediction files. [Executed analysis](./eeye_part3.ipynb) · [Project files and analysis script](https://github.com/Kent0625/My_DS_Portfolio/tree/main/final-project).
- Takehi and colleagues, [Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/).
- The fusion reference uses Keras. The comparison uses OpenCV, NumPy, pandas and scikit-learn. [Keras](https://keras.io/) · [OpenCV](https://opencv.org/) · [NumPy](https://numpy.org/) · [pandas](https://pandas.pydata.org/) · [scikit-learn](https://scikit-learn.org/).


## Filter provenance and expanded held-out test

The filter is **hand-designed and implemented in LLM-assisted code**. Its definition is explicit: start with a 16 × 16 array of ones, set the upper eight rows to −1, and normalize to unit Euclidean norm. That gives upper weights of −1/16 and lower weights of +1/16. The original implementation provides no separate experiment in which an LLM independently discovered these weights.

We retained the original five structured features, ridge penalty of 1, three random-filter seeds (7, 19, 43), resize procedure and tolerance. In each of 14 folds, every sequence derived from one base image was held out. Standardization and the regression readout were fit on the other 13 bases only. Each of the 3,000 sequences was scored once per method. The table gives each base image equal weight.

| Input to ridge regression | Mean MAE (D) | Mean within 0.50 D |
| --- | ---: | ---: |
| Structured features alone | 1.544 | 35.28% |
| Structured plus hand-designed filter | 1.053 | 29.52% |
| Structured plus random filter, seed 7 | 1.542 | 34.60% |
| Structured plus random filter, seed 19 | 1.535 | 32.79% |
| Structured plus random filter, seed 43 | 1.541 | 35.26% |

Against the structured baseline, the hand-designed filter reduced MAE on **all 14 base images**. Its per-base reduction ranged from 0.243 to 0.677 D. Half-diopter accuracy fell on 12 bases, tied on one and rose on one. The effect on average error therefore extends beyond the original two test bases, while the tolerance trade-off persists.

This retrospective check expands held-out coverage within the existing simulator corpus. The original two-base results were already known when the check was planned. Independent acquisition of additional base images would provide a prospective test. The saved CNN–MLP scores belong to the original split. A paired CNN–MLP comparison with and without this filter, followed by independent device recordings with reference measurements, remains future work.

[Per-base results (CSV)](https://github.com/Kent0625/My_DS_Portfolio/blob/main/final-project/eeye_grouped_results.csv) · [Reproduction script](https://github.com/Kent0625/My_DS_Portfolio/blob/main/final-project/eeye_grouped_comparison.py).

## Weekly submission record

This phase narrative is reconstructed from the project artifacts. The group still needs to record the week or meeting date, contributors, discussion and decisions, and complete its Phase 5 peer evaluation using the course process.
