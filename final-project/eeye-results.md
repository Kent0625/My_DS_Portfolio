# What improved on the held-out base images?

| Method | Test MAE (D) | Within 0.50 D |
| --- | ---: | ---: |
| Five structured features alone | 1.4695 | 37.98% |
| Five features plus written image filter | 0.9403 | 32.69% |
| Five features plus random filter (range across three seeds) | 1.4685–1.4726 | 34.13–37.98% |
| Saved SimpleCNN + MLP, five features | 0.3163 | 80.05% |
| Saved SimpleCNN + MLP, seven features including crescent slope | 0.2528 | 84.13% |

## Phase narrative

Adding the written filter lowered MAE by 0.5292 D. Adding a random filter produced almost the same MAE as the five features alone. That supports the choice of a vertical brightness pattern for this simulator. The fraction within half a diopter fell by 5.29 percentage points, however. A lower average error can coexist with fewer predictions inside a fixed tolerance.

The filter design and ridge penalty were held fixed across comparisons. The three seeds test sensitivity to random filter choice. They do not represent a hyperparameter search. The seven-feature fusion model, which includes crescent-slope measurements, had the lowest MAE and the highest half-diopter accuracy.

## Challenge and possible improvement

All 416 test sequences come from two base images, and the simulator explicitly renders the crescent cue. A follow-up could add the written feature to the full fusion model, choose settings on validation images, and compare with the unchanged fusion model on additional held-out base eyes. Device recordings paired with independent reference measurements would address transfer to real eyes.

## Weekly submission record

This phase narrative is reconstructed from the project artifacts. The group still needs to record the week or meeting date, contributors, discussion and decisions, and complete its Phase 4 peer evaluation using the course process.
