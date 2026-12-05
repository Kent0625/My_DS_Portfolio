# Experiment log · 5 December 2026

| Run | Execution and outcome | Evidence in results.zip |
| --- | --- | --- |
| Identity and replay | Three-sequence smoke test followed by all 15,000 crops. The saved F7 graph reproduced all 416 held-out estimates within 0.000002 D. | audit.json, splits.csv, source_hashes.json |
| Historical controls | Re-executed the original ridge split, all 14 ridge folds, and the compact ten-epoch comparison. Recomputed the individual CNN/MLP prediction metrics and checked the original MLP seed averages. | original_grouped.csv, eeye_epochs.csv, historical.csv, historical_mlp_averages.csv |
| Frozen trained network | Seven arms × three seeds. All validation minima occurred at epoch zero. Continuing training provided no selected improvement. | fusion.csv, epochs.csv, predictions.csv |
| Trainable fusion network | Nine end-to-end fits on the same 64 training sequences. Mean programmed MAE was 1.4230 D against 1.4317 D with no branch. | joint.csv, joint_epochs.csv, pilot_split.csv |
| First-layer initialization | Ran 18 three-epoch fits and 18 ten-epoch fits. The latter repeat the same seed/split protocol with more optimization. Ten-epoch validation fluctuated strongly across seeds. | pilot.csv, ten/pilot.csv, ten/pilot_epochs.csv |
| Grouped and small-data fits | 1,260 ridge fits including repeated full-size deterministic controls. 198 fresh fusion fits include 126 full-fraction runs on 14 outer bases and 72 additional smaller fits on two bases. | grouped.csv, grouped_fusion.csv, grouped_fusion_splits.csv, paired.csv |
| Perturbation and error analysis | Evaluated six image conditions on the original F7 graph. Analyzed errors by target range, brightness and source. Measured disagreement from the ten-epoch models. | stress.csv, subgroups.csv, largest_errors.csv, ensemble.csv |
| Deployment | Exported and reloaded the F7 TorchScript model locally. The serialized graph matched eager outputs on all 416 sequences. The documented Pi hotspot SSH endpoint was unavailable. | benchmark.json |

The Windows laptop used CPU PyTorch and up to four threads per training process. Individual run times are recorded in seconds where training occurred. Some jobs shared the laptop. Elapsed time therefore includes variable contention. The original capstone records about 7,038 seconds for one F7 SimpleCNN training run. An equivalent 14-fold, three-seed, three-arm end-to-end replication would require roughly 246 hours at that historical rate. The grouped experiment therefore froze a newly randomized image encoder, while the smaller initialization and joint pilots trained the full graph.

The package registry initially blocked a local MyST install. A branch-only GitHub Actions build uses Node 22 and MyST 1.15.0, checks all five phase routes and saves the rendered book. Clinical validation, a reference-linked prospective test, and Raspberry Pi timing remain open. No clinical score or on-device speedup was inferred.
