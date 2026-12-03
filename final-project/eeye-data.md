# From five-frame captures to one labeled example

## Phase narrative

The source audit identified two kinds of evidence. The capstone’s `GROUNDED_DATA.csv` has 59 rows of measurements useful for grounding the simulator. Supervised targets come from `simulation_output1/data.csv`, where each row identifies a simulated sequence and its spherical equivalent. The 3,000 sequences contain 15,000 frames in total.

| Saved split | Base images | Sequences |
| --- | ---: | ---: |
| Training | 10 | 2,138 |
| Validation | 2 | 446 |
| Test | 2 | 416 |

Many generated eyes share an underlying image. A frame-level split could let the same base appearance enter training and testing. The analysis joins the target table to `results1/splits.csv` by sequence, checks that each base image belongs to one split, and keeps all five frames together.

## Preprocessing

For the written-filter experiment, each frame is read in grayscale and resized to 16 × 16. Responses are averaged across the sequence. The five accompanying features are working distance, pupil-diameter mean and variance, and brightness mean and variance. Standardization uses training rows only. The original Part 3 CNN uses its own image pipeline, so the matched written-versus-random comparison provides the cleaner test of the spatial pattern.

## Weekly submission record

This phase narrative is reconstructed from the project artifacts. The group still needs to record the week or meeting date, contributors, discussion and decisions, and complete its Phase 2 peer evaluation using the course process.
