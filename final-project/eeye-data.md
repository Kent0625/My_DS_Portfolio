# Data provenance and grouped evaluation

|Source|Observation|Independent grouping used here|Evidence available|
|---|---|---|---|
|Historical Part 3|Five-frame simulated sequence plus structured measurements|14 base images|Executed comparison notebook, fold counts and epoch scores|
|Historical grounding table|Reported 59 measurement rows without paired spherical equivalent|Unknown|Description only; the original rows and simulator fitting procedure require inspection|
|Companion EPR simulation|One grayscale camera background with a synthetic signed crescent at one target value|11 people, 22 eye backgrounds, 726 renderings|Pinned generator, metadata, crops, split manifest and row-level outputs|

The saved Part 3 notebook prints 2,138 training, 446 validation and 416 test sequences from 10, two and two base images. The grouped CSV independently sums to 3,000 sequences per method. The five-frame contract implies 15,000 frame uses. Actual file count, content uniqueness, patient identity across base files and grounding measurements remain unverified. The historical ridge standardizer fits on training rows. The Keras preprocessing and provenance of the two crescent-slope features still require the private source bundle. [Archived comparison notebook](./eeye_part3.ipynb) · [Audit](./research/RESEARCH_AUDIT.md)

## Companion data path

The companion generator uses a top-oriented LED model. It flattens a background pupil slope, overlays a crescent with target-dependent sign, width and brightness, and adds noise. It renders each background once for each value from −4 through +4 D in 0.25 D steps. These labels describe the renderer. Neither a path containing the grid index nor a seed computed from that index is an admissible predictor. Working distance is missing. [Generator source](https://github.com/Kent0625/E-Eye-Hybrid-EPR-Pipeline/blob/43703be9a66325f0e15539ee8784a6b7c211d5c3/epr_sim.py)

```{figure} ./research/figures/pipeline.svg
:alt: Companion pipeline from camera background and controlled synthetic target to a held-out prediction.

Companion pipeline from camera background and controlled synthetic target to a held-out prediction.
```

One image is reduced from 160 × 160 to 16 × 16 grayscale pixels by box averaging and divided by 255. The five descriptors are whole-image mean and standard deviation, central 8 × 8 mean and standard deviation, and mean absolute horizontal pixel difference. The seven-descriptor variant adds upper and lower central-region means. These are pixel summaries, distinct from the Part 3 sensor features. Their normalization uses only the selected training subset.

For each outer fold, all derivatives of both eyes of one participant are held out. The next two participants in sorted cyclic order form grouped validation. The remaining eight supply training data. Each rendering receives one out-of-fold prediction per model and seed. A second experiment retains the upstream seven/two/two partition while varying training size. The loader checks group disjointness, reused paths and exact decoded-frame duplicates across groups. Near duplicates and shared acquisition conditions remain possible. [Reproduction instructions](./research/README.md)
