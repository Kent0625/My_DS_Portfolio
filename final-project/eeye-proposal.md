# Can programmed weights improve E-Eye’s refractive-error estimates?

## Background and research gap

E-Eye uses short eye-image sequences and structured measurements to estimate spherical equivalent (SE) in diopters (D). In the capstone simulator, the direction and strength of a bright pupil crescent vary with assigned refraction. A convolutional neural network (CNN) can learn spatial patterns across frames. A multilayer perceptron (MLP) can combine diameter, brightness and gradient measurements. The research question is whether explicitly coding the direction of the brightness gradient gives that network information it would otherwise miss. Real photorefraction studies also document variation in the calibration relating luminance slope to refraction. [Bharadwaj et al., 2013](https://doi.org/10.1364/JOSAA.30.000923)

## Objectives and hypotheses

1. **Does the pattern encode a useful cue?** Compare five structured features alone with those features plus a fixed programmed or scale-matched random projection. The prediction is lower base-averaged MAE with the programmed projection.
2. **Does the cue add to a CNN–MLP?** Give the original Part 3 fusion network a matched scalar branch. Measure improvement over the same model with no extra branch and with a random branch. F7 already contains measured gradient slope, so redundancy is a plausible outcome.
3. **Does programming help learning?** Compare initial, epoch-by-epoch and validation-selected performance of He, Xavier, matched random and domain-programmed first-layer weights. Vary the number of training sequences and source bases and measure between-seed and between-base variation separately.
4. **Where does the estimate break down?** Examine target ranges, perturb camera inputs and measure laptop inference time. The practical endpoint for this study is simulator performance.

## Phase narrative

The proposal turns a broad claim about weight programming into three separate tests: a fixed feature, an extra branch and an initialization. Each can succeed or fail independently. Mean absolute error is the primary outcome. The fraction within 0.50 D is a second outcome because a method can reduce large errors while moving more borderline estimates outside that tolerance.

[Continue to data and preprocessing](./eeye-data.md) · [Experiment plan](https://github.com/Kent0625/My_DS_Portfolio/blob/eeye-research-improvement-20261205/final-project/research/EXPERIMENT_PLAN.md)
