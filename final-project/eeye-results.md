# Results on held-out base images and participants

## Historical evidence

|Part 3 result|MAE (D)|Within 0.50 D|Evidence|
|---|---:|---:|---|
|Five features, ridge, two test bases|1.4695|37.98%|Saved notebook output|
|Five features plus programmed filter, ridge|0.9403|32.69%|Saved notebook output|
|Five features plus random filter, ridge|1.4685–1.4726|34.13–37.98%|Saved notebook output across three filters|
|Five-feature SimpleCNN–MLP|0.3163|80.05%|MAE printed in archive; rate reported in text only|
|Seven-feature SimpleCNN–MLP|0.2528|84.13%|MAE printed in archive; rate reported in text only|

In the archived leave-one-base-out ridge comparison the programmed filter lowered MAE on all 14 bases. The equal-base average changed from 1.544 to 1.053 D, a paired change of −0.491 D (descriptive 95% base bootstrap interval −0.553 to −0.425). The fraction within half a diopter fell from 35.28% to 29.52%. Reducing the size of large errors can lower MAE even if fewer predictions meet a fixed tolerance. The chronological order matters. The original test bases had already been examined before the 14-fold analysis.

```{figure} ./research/figures/archive_folds.svg
:alt: Each point is the saved held-out MAE for one historical base. Lines connect matching methods across the 14 file numbers.

Each point is the saved held-out MAE for one historical base. Lines connect matching methods across the 14 file numbers.
```

The earlier experiment on initialization used a trainable linear image projection and MLP, without a CNN. After ten epochs its three-seed validation MAEs were 0.781 D (He), 0.776 D (Xavier) and 0.770 D (programmed). Corresponding within-0.50 D rates were 43.72%, 44.25% and 43.57%. These small differences depend on seed and endpoint. [Archived epoch scores](./eeye_epochs.csv)

## Companion CNN ablations

Across 11 participant folds, the fixed programmed model averaged 0.575 D, the random control 0.596 D and plain five-descriptor fusion 0.567 D. Programmed minus random was −0.021 D (95% paired participant bootstrap interval −0.142 to +0.078). Programming improved five of eleven fold means. Programmed minus plain fusion was +0.007 D (−0.115 to +0.097). Both comparisons leave a benefit unresolved.

```{figure} ./research/figures/models.svg
:alt: Mean MAE and one sample standard deviation across held-out participants, after averaging the three seeds within each fold. Ridge is deterministic.

Mean MAE and one sample standard deviation across held-out participants, after averaging the three seeds within each fold. Ridge is deterministic.
```

The image-only CNN reached 0.509 D, compared with 2.073 D for ridge and 2.135 D for the descriptor MLP. Adding two region means to compact fusion produced 0.749 D. Descriptor definitions differ from historical F7. Among trainable spatial initializations, MAE was 0.497 D for He, 0.513 D for Xavier, 0.564 D for scale-matched random and 0.673 D for programmed. He and Xavier have nearly identical theoretical variances for a 256-to-one layer. Their results should be interpreted in the context of only three seeds.

```{figure} ./research/figures/loss.svg
:alt: Epoch-zero and subsequent MAE for one prespecified outer fold and seed. Curves end when validation patience or the epoch cap is reached.

Epoch-zero and subsequent MAE for one prespecified outer fold and seed. Curves end when validation patience or the epoch cap is reached.
```

## Four-block fusion check

We also reconstructed the four-block CNN and larger MLP widths described in the capstone. This supplementary experiment used the same companion 16 × 16 crops, the published seven/two/two participant partition, five paired seeds, Adam at 0.001, batch size 16, up to 34 epochs and validation patience six. Mean test MAE ± seed SD was 0.733 ± 0.126 D for plain fusion, 0.752 ± 0.138 D for matched random and 0.785 ± 0.137 D for programmed. The matched branches each contained 272,737 coefficients. The programmed-minus-random difference had opposite signs on the two held-out people. This is a capacity check on a previously examined split. The original Keras input pipeline and weights remain unavailable. [Per-run results](./research/results/four_block/runs.csv)

## Sample efficiency and robustness

Subsampling uses the same validation and test participants at every size. At 75% of rows (346 images), fixed programming gave 0.797 D, compared with 1.176 D for random and 1.360 D for plain fusion. At all 462 images the values were 1.215, 1.089 and 1.210 D. With five training participants they were 1.673, 1.634 and 1.634 D. A consistent sample-efficiency advantage did not emerge. Seed variation was large on this two-person test partition.

```{figure} ./research/figures/sample_efficiency.svg
:alt: Mean test MAE versus training images and independent training people. Shading is one standard deviation over three seeds, with one nested subset per training size.

Mean test MAE versus training images and independent training people. Shading is one standard deviation over three seeds, with one nested subset per training size.
```

Applying 0.9× gain raised fixed-program MAE by 0.039 D on average. A 1.1× gain raised it by 0.036 D. An additional Gaussian read-noise draw with standard deviation 0.6 native gray levels, the scale in the upstream simulator, had little effect after downsampling. Gain, a +5-level offset, one-pixel Gaussian blur radius and a two-native-pixel right shift are sensitivity probes. Hardware-derived operating ranges and distance effects remain unknown. Each challenge recomputed all descriptors from the perturbed crop.

```{figure} ./research/figures/robustness.svg
:alt: Change from clean MAE for the same held-out participants. Points show equal-fold means and bars show fold standard deviations, after averaging seeds.

Change from clean MAE for the same held-out participants. Points show equal-fold means and bars show fold standard deviations, after averaging seeds.
```

## Prediction errors and disagreement

Averaging the three out-of-fold fixed-program predictions gave 0.528 D MAE, 0.659 D RMSE and −0.006 D mean signed error. The small aggregate bias conceals variation across eyes. Base-level MAE ranged from 0.275 to 1.258 D. The largest error was 1.880 D on a +0.50 D rendering predicted at −1.380 D. The darkest third of images had 0.621 D MAE versus 0.434 D in the middle third. Different people contribute to those brightness groups, so this comparison does not identify a causal illumination effect.

```{figure} ./research/figures/predicted.svg
:alt: Each point compares the ensemble estimate to the generator target. The dashed diagonal represents perfect agreement.

Each point compares the ensemble estimate to the generator target. The dashed diagonal represents perfect agreement.
```

```{figure} ./research/figures/residuals.svg
:alt: Distribution of signed ensemble errors across 726 renderings. Observations from the same participant share a background source.

Distribution of signed ensemble errors across 726 renderings. Observations from the same participant share a background source.
```

```{figure} ./research/figures/ranges.svg
:alt: Mean absolute ensemble error at each simulated diopter, with one standard deviation across renderings at that target. The lower band is clipped at zero. Each grid point has 22 backgrounds.

Mean absolute ensemble error at each simulated diopter, with one standard deviation across renderings at that target. The lower band is clipped at zero. Each grid point has 22 backgrounds.
```

Mean seed disagreement was 0.311 D. Its Spearman correlation with absolute error was 0.079. Disagreement alone gave little guidance about the largest misses. The grid is balanced by construction, so it cannot characterize clinically underrepresented prescriptions.

## Computation

On the upstream two-person test partition, a frozen ImageNet MobileNetV2 encoder yielded 1.679 D mean MAE. Updating its last projection yielded 1.512 D. The three-seed pilot used 64 × 64 inputs and different training settings from compact fusion. Its role is a paired transfer baseline. The compact programmed export matched eager predictions on its held-out participant. Quantizing its linear layers increased serialized size and did not lower file-to-prediction latency in the measured trial. No Raspberry Pi was attached.

```{figure} ./research/figures/efficiency.svg
:alt: Error versus single-input latency measured on one x86 CPU thread. Timings cover the model or ridge pipeline given prepared inputs.

Error versus single-input latency measured on one x86 CPU thread. Timings cover the model or ridge pipeline given prepared inputs.
```

[Detailed results and statistical definitions](./research/RESULTS_SUMMARY.md) · [Reproduction instructions](./research/README.md)
