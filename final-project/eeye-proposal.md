# Can programmed crescent weights improve E-Eye’s refractive-error estimates?

## Background

E-Eye aims to estimate spherical equivalent in diopters from short eye-image sequences and measurements such as working distance. Its simulator places a bright crescent on different sides of the pupil as refractive direction changes. A CNN can learn where image patterns occur, while an MLP can learn how the measurements relate to the target. Together they provide a multimodal deep learning benchmark for a simpler question: how much information can one deliberately written image filter capture?

## Objectives

1. Compare the five structured features alone with the same features plus a programmed top-to-bottom brightness filter.
2. Test whether the chosen spatial pattern improves on three random patterns of equal size and weight norm.
3. Compare both error magnitude and half-diopter accuracy with the capstone’s saved CNN–MLP predictions.

## Phase narrative

The proposal narrows the capstone’s broader screening goal to an experiment with a measurable outcome. The primary measure is mean absolute error (MAE). A second measure, the fraction within half a diopter, captures a different practical question: how often does a prediction land close to its target? The scope is simulator performance because the available grounded table lacks paired refractive targets.

## Weekly submission record

This phase narrative is reconstructed from the project artifacts. The group still needs to record the week or meeting date, contributors, discussion and decisions, and complete its Phase 1 peer evaluation using the course process.
