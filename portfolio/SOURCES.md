# Content provenance

The redesign uses the sources below. Saved outputs are not represented as fresh model executions.

| Claim or visual | Source | Scope |
| --- | --- | --- |
| Student program and internship interest | Original `intro.md` | Self-description already present in the portfolio |
| Sunspot plot | `interactive/sunspots/data.js` | 60 observations and 24 rounded forecast rows; no smoothing or invented data |
| 2019 RMSE 3.88 | `projects/sunspot-forecast.md`; saved DS412 ARIMA notebook output inspected during audit | One-year test, not the subsequent 24-month outlook |
| E-Eye historical comparison | `final-project/research/RESULTS_SUMMARY.md` and `figures/models.svg` in that directory | 416 simulated sequences from two bases |
| E-Eye grouped finding | Same results summary | F7 fixed-encoder comparison; programmed vs matched random interval spans zero |
| Senate record count and proportions | https://github.com/Kent0625/ML_FINAL_PROJECT/blob/main/README.md | Reported historical dataset, not prediction scores |
| Senate deployment method | https://github.com/Kent0625/ML_FINAL_PROJECT/blob/main/train_model.py | Balanced sample; stratified holdout; training-only text and rate mappings |
| Senate macro-F1 0.51 | Previous portfolio case study | Historical documented result; current artifact correspondence unverified |
| SmartTrip 47 named records | https://github.com/Kent0625/smartrip_cdo/blob/main/cdo_attractions_revised2.1.csv | CSV parsed and nonempty name rows counted during inspection |
| SmartTrip pipeline | `src/rag_pipeline.py` and `src/prompts.py` in that repository | Budget and interest filtering; other constraints are prompt requests |
| Weight-space results | `projects/05_weight_space_programming.md`, `experiments/weight_space_programming/results/summary.csv` and `figure_2_accuracy.png` | Binary Fashion-MNIST; one fixed candidate; validation means across three seeds |

LinkedIn could not be fetched and Facebook returned no usable content. No biography or credential claims were inferred from either.

The previous SmartTrip zero-hallucination and clustering-rate claims were removed from the authored summary because the inspected code does not establish them. Original posters remain labeled as historical artifacts.

## Updating

Edit `portfolio/content.ts` and `portfolio/components.ts`, then run `bun run generate`. Keep score labels, evaluation populations, and limitations together. Figures in `assets/portfolio/` are generated from documented data by `portfolio/charts.ts`.
