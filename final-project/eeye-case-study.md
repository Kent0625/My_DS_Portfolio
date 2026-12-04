# Does a programmed spatial filter improve E-Eye?

**A hand-designed brightness filter improved the historical ridge model on every saved base-image fold. A new grouped simulation did not establish an additional benefit inside a CNN–MLP.** These results answer different engineering questions. The ridge readout gains access to spatial information it otherwise lacks. A CNN already has access to the pixels.

## Research question and approach

E-Eye estimates spherical equivalent, $SE=S+C/2$, from eye imagery and available measurements, where $S$ is sphere and $C$ is cylinder in diopters. The experiments use generated targets. The proposed optical cue is the difference in brightness between the upper and lower image halves. Assigning a neuron positive weights below the midline and equal negative weights above it implements this cue directly.

The original five-frame study used simulated sequences and five or seven structured measurements. Its two test base eyes were examined before a retrospective 14-base analysis. We reaggregated its saved scores and inspected the executed comparison notebook. For a separate reproducible experiment, we used the author's single-frame EPR simulation from 22 eye backgrounds belonging to 11 participants. Its structured inputs are pixel descriptors. New folds keep both eyes and all renderings of each test participant together. The two corpora have different sensors, feature definitions and model budgets. [Data and preprocessing](./eeye-data.md) · [Historical notebook](./eeye_part3.ipynb)

The companion CNN embeds a resized image, an MLP embeds the descriptors and a regression head combines them. The additional branch is a 256-coefficient spatial projection. The random control shuffles precisely the same positive and negative values. We also varied whether they train, compared He and Xavier starts, varied training size, challenged capture conditions and tested a pretrained encoder. Three optimization seeds share partitions and matched model conditions. Checkpoints are selected on inner validation participants. [Model design](./eeye-design.md) · [Research references](./research/LITERATURE.md)

## Findings

|Evidence and evaluation unit|Result|Interpretation|
|---|---|---|
|Historical ridge, 14 archived base folds|Programmed minus structured-only MAE −0.491 D, 95% paired interval [−0.553, −0.425]; within-0.50 D fell 5.76 percentage points|The filter supplies useful simulator information for average error, with a tolerance trade-off.|
|Historical CNN–MLP, original two-base test split|Seven-feature MAE 0.2528 D appears in saved notebook output. The published 84.13% within 0.50 D lacks a traceable calculation in that notebook.|The MAE can be traced. Independent verification of both metrics requires row-level predictions.|
|Companion CNN–MLP, 11 participant folds|Fixed programmed minus matched random MAE −0.021 D, 95% paired interval [−0.142, +0.078]. Against plain fusion the difference was +0.007 D.|Additional predictive value remains inconclusive. The filter lowered fold MAE on five people versus random.|
|Four-block CNN–MLP reconstruction, two companion test participants|Five-seed MAEs were 0.733 D plain, 0.752 D random, 0.785 D programmed.|The larger network also showed no mean benefit on this split.|
|Trainable initialization, same companion architecture|Programmed 0.673 D, matched random 0.564 D, He 0.497 D, Xavier 0.513 D|Programming did not improve the mean held-out result under this budget.|
|Sample-size and capture studies|The ordering changed with subset size. A 10% decrease in gain increased fixed-program MAE by 0.039 D on average.|Sample efficiency and acquisition robustness are conditional on training people and the renderer.|
|Three-model ensemble|MAE 0.528 D. Rates within 0.25, 0.50 and 1.00 D were 28.24%, 56.20% and 86.36%.|Seed disagreement correlated weakly with absolute error. Clinical uncertainty calibration remains open.|

Intervals resample paired groups after averaging seeds. There are few groups and the training partitions overlap. The original frames and individual synthetic renderings do not provide thousands of independent tests. Loss curves, predictions, residuals, fold comparisons, sample-size curves and CPU timing appear in [Results and discussion](./eeye-results.md).

## Reflection and next experiment

The negative control changed the scientific interpretation. The archived ridge effect is large and consistent, but attributing that benefit to initializing a deep network would conflate a new input with a different starting point. The comparison inside fusion gives a more limited result. Its uncertainty still allows modest gains and losses. A defensible next experiment is to recover the original Part 3 simulator and predictions, audit how slope and distance were generated, then run the locked CNN controls on the five-frame corpus. Prospective evaluation requires new consented participants, measured acquisition variation and paired clinical refractions.

The one-thread export and benchmark establish CPU execution on the tested x86 host. Real-time acquisition, Raspberry Pi performance and diagnostic effectiveness remain unverified. [Limitations and AI disclosure](./research/LIMITATIONS.md)

## Reproducibility and authorship

The original notebook and CSVs are preserved. New code, splits, configuration, per-run and per-row outputs, statistical summaries and figure generation are documented in the reproduction guide. OpenAI Codex assisted with code, analysis, execution, literature checks and writing. The filter pattern was hand-designed. This report makes no claim about individual team contributions. [Reproduction guide](./research/README.md) · [Audit](./research/RESEARCH_AUDIT.md) · [Experiment log](./research/EXPERIMENT_LOG.md)
