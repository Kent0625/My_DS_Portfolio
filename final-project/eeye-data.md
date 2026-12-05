# What one E-Eye observation represents

The Part 3 bundle contains **3,000 labeled simulated sequences**, each with five related frames. Fourteen source images supply the underlying textures. The 59 real grounding rows supply diameter and brightness statistics. Their table contains no paired spherical-equivalent targets. The capstone's separate private reference sheet lacks instance identifiers for capture-level matching.

![Simulator data flow, Part 3 CNN–MLP blocks and fixed programmed mask](./research/figures/design.svg)

*The split applies to source images. Five frames produce one prediction. The mask on the right is the separate full-frame projection.*

## Preprocessing and leakage checks

The historical split contains 2,138 training sequences from ten bases, 446 validation sequences from two bases and 416 test sequences from two bases. An independent loader decoded all frames, cropped pixels 20 through 299 on each axis and area-resized to 96 × 96. Every array matched the archived cache. Exact pixel hashes found zero duplicate crops across splits.

F5 includes pupil diameter mean and variance, brightness mean and variance, and mean working distance. F7 adds gradient slope mean and variance. The CNN–MLP uses log-transformed variances and training-only feature normalization. The historical ridge experiment standardized its original five features directly. The 16 × 16 programmed projection uses the full frame. The independent ridge fits and new fusion branches use transforms fitted only to their training rows.

## How the target enters the simulator

The generator chooses SE before rendering. Its sign selects crescent orientation, and its magnitude controls the rendering amplitude and gamma. It measures slope from the rendered grayscale pupil using simulator geometry before optional color mapping. Thus slope can predict a label by construction even if there is no train–test overlap. Class, SE, filenames, IDs and rendering controls are excluded from the predictors. Working distance is fixed at 225 mm.

## Phase narrative

The audit separated two questions. Exact frame replay and disjoint base assignments establish what the saved experiment measured. Device transfer raises a separate question about mask quality, exposure, patient identity and optical calibration. The grouped experiments reuse known simulator bases and provide retrospective evidence. A fresh clinical test would require independently collected, reference-linked recordings.

[Model design](./eeye-design.md) · [Research audit](https://github.com/Kent0625/My_DS_Portfolio/blob/eeye-research-improvement-20261205/final-project/research/RESEARCH_AUDIT.md)
