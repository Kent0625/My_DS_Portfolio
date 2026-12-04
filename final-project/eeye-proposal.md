# Can a programmed crescent filter improve refractive-error estimates?

E-Eye studies spherical equivalent, a continuous refractive measurement in diopters (D). In eccentric photorefraction, an off-axis light source can produce a brightness gradient across the pupil. Its direction motivates a signed spatial filter. Its magnitude also depends on acquisition and individual calibration. The study tests whether giving a network this cue helps it estimate a simulator's target on an unseen eye background. [Photorefraction calibration study](https://doi.org/10.1364/JOSAA.30.000923)

The original capstone combines short image sequences with measurements of working distance, pupil size and brightness. A hand-designed filter subsequently improved its ridge readout on saved folds. That result leaves a research gap. A CNN might already learn the same cue, and adding a feature increases the fusion head's capacity.

## Questions and hypotheses

1. Does a fixed, signed contrast projection lower held-out MAE beyond both plain CNN–MLP fusion and an equally sized random projection? The primary hypothesis predicts a negative paired MAE difference against random.
2. Does the same spatial pattern help as an initialization? Compare identical trainable layers from epoch zero and separately compare frozen and trainable versions.
3. With fewer training images or independent people, does the programmed model reach lower error under a common training budget? Does the effect persist under acquisition perturbations?
4. How do signed errors, tolerance rates, seed variability and deployment cost qualify any apparent gain?

The historical evidence and the new companion simulation have different targets, inputs and sampling protocols. Each comparison is conducted within its own corpus. Independent clinical measurements are needed to establish real-world performance. [Data provenance](./eeye-data.md) · [Experiment plan](./research/EXPERIMENT_PLAN.md)
