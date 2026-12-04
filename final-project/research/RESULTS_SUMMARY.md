# Results summary

## Historical Part 3

The archived 14-base ridge fold means are 1.544 D for five features and 1.053 D with the fixed projection. The paired change is −0.491 D, with a descriptive 95% interval of −0.553 to −0.425 D. All 14 paired MAEs decreased. The within-0.50 D rate fell from 35.28% to 29.52%. The three random-filter fold means are 1.542, 1.535 and 1.541 D. See results/summary/archive_folds.csv and archive_paired.csv. The historical 0.2528 D is traceable to executed stdout. The 84.13% rate appears in the report only.

## Companion participant-held-out scores

Each row averages seeds within each participant, then gives every participant equal weight. Fold SD is across these participant means. Seed SD is across the three seed means separately. Error and bias units are D. Tolerance columns are percentages. The deterministic ridge has no seed SD.

|Model|MAE|Fold SD|Seed SD|RMSE|Median AE¹|Bias|R²|≤0.25|≤0.50|≤1.00|Parameters|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|cnn|0.509|0.134|0.039|0.603|0.476|0.024|0.929|29.752|57.530|88.338|2833|
|fusion5|0.567|0.200|0.128|0.679|0.527|0.030|0.896|29.201|54.178|86.318|3193|
|fusion7|0.749|0.258|0.074|0.889|0.674|-0.030|0.836|21.534|42.241|71.901|3217|
|he|0.497|0.135|0.035|0.595|0.455|-0.001|0.931|31.451|57.254|89.118|3473|
|mlp5|2.135|0.273|0.092|2.565|1.950|0.183|-0.204|6.703|13.499|26.400|409|
|program fixed|0.575|0.133|0.011|0.691|0.511|-0.006|0.908|28.375|50.964|83.104|3473|
|program tuned|0.673|0.216|0.158|0.792|0.605|-0.026|0.862|23.967|46.878|78.007|3473|
|random fixed|0.596|0.220|0.044|0.703|0.549|0.056|0.889|27.456|52.479|83.287|3473|
|random tuned|0.564|0.141|0.080|0.664|0.509|-0.030|0.911|26.538|53.122|84.986|3473|
|ridge|2.073|0.129|—|2.410|2.032|0.013|-0.029|5.923|11.846|24.105|6|
|xavier|0.513|0.134|0.019|0.610|0.464|0.044|0.928|30.165|55.464|88.246|3473|

¹ Mean of fold/seed medians. RMSE and R² are likewise macro-averaged. The ensemble metrics use one averaged prediction per row.

The primary paired difference (programmed fixed minus random fixed) was −0.021 D, descriptive 95% interval [−0.142, +0.078], five lower and six higher. The exact two-sided sign test gives p = 1.00. Against plain fusion the difference was +0.007 D [−0.115, +0.097]. The programmed start reduced validation loss faster initially in some fits, but its trainable model averaged 0.109 D higher held-out MAE than matched random [−0.025, +0.269]. Epoch-zero mean validation MAEs were 2.067 D for programmed and 2.064 D for matched random. At epoch one they were 2.050 and 2.061 D. See results/companion/epochs.csv.gz for complete trajectories.

The fixed programmed arm had lower seed SD of the overall mean than matched random (0.011 versus 0.044 D). With three seeds, this is descriptive evidence about this configuration. Tuning the programmed weights increased seed SD to 0.158 D.

## Resource and subgroup evidence

On the fixed seven/two/two participant partition, training the last ImageNet MobileNetV2 projection gave 1.512 ± 0.036 D MAE versus 1.679 ± 0.101 D with the encoder frozen (three-seed mean ± SD). These are single-frame transfer pilots. Both have 2,225,153 parameters. Fine-tuning changes the number optimized from 1,281 to 413,441. See results/transfer/scores.csv.

The chosen compact float graph occupied 40,090 bytes on disk. Reserializing for a matched in-memory comparison gave 38,756 bytes for float and 40,991 for dynamic linear INT8. One-crop forward medians were 0.028 and 0.027 ms, and warm-file-to-prediction medians 0.404 and 0.446 ms, respectively. Timings exclude camera acquisition. The quantized version changes outputs slightly. On this one participant, MAE was 0.324 and 0.319 D. A single-fold trial cannot establish a population benefit. See results/summary/deployment.csv.

[Figures, learning curves, robustness and subgroup interpretation](../eeye-results.md) · [Reproduce every table and plot](README.md)

## Four-block architecture sensitivity

On the existing two-participant test partition, the five-seed four-block fusion means were 0.733 D (plain), 0.752 D (random fixed) and 0.785 D (programmed fixed). Paired programmed minus random differences averaged −0.039 D for one person and +0.106 D for the other. There are too few people here to draw a generalization conclusion. The new graph reconstructs the reported capstone widths and training budget with 16 × 16 companion crops. [Fit metrics](results/four_block/runs.csv) · [Prediction rows](results/four_block/predictions.csv)
