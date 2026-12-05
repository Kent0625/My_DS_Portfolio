# E-Eye research reproduction guide

This directory tests a hand-designed pupil-brightness prior in the Part 3 CNN–MLP. The original capstone notebook remains in the parent directory. Start with [results](RESULTS_SUMMARY.md), [audit](RESEARCH_AUDIT.md), [protocol](EXPERIMENT_PLAN.md), [run log](EXPERIMENT_LOG.md), [limitations](LIMITATIONS.md) and [research sources](LITERATURE.md).

## Reproduce the figures with public files

The [numerical bundle](results.zip) contains synthetic prediction tables, split manifests, per-seed and per-fold scores, checkpoint selection histories, hardware timings and SHA-256 checksums. It contains no eye images or private patient identifiers. Instance labels refer to simulator sequences. The [analysis notebook](research_review.ipynb) uses only these public results.

From this directory with Python 3.13.5:

```sh
python -m pip install -r requirements.txt
python -m zipfile -e results.zip outputs
python -m unittest test_smoke
python paired_analysis.py outputs
python figures.py outputs figures
```

The local experiments used the CPU build of PyTorch 2.14.0. For the website, the research branch uses Node 22 and MyST 1.15.0. From the repository root, run `npm exec --yes --package=mystmd@1.15.0 -- myst build --html`. The branch workflow builds a review artifact. Publication to the portfolio is a separate main-branch deployment.

## Replay from the original capstone

Set `ROOT` below to the authorized local `E-Eye_Part3_CNN_MLP` directory. Commands use POSIX shell syntax. In PowerShell use `$ROOT = (Resolve-Path 'path/to/E-Eye_Part3_CNN_MLP').Path` and pass `"$ROOT"`. Run the following from this research directory in a fresh output folder. The original simulation, cached 96-pixel crops, Keras checkpoint and measurement table are required. The code never writes into the source bundle.

```sh
ROOT=/absolute/path/to/E-Eye_Part3_CNN_MLP
python verify.py "$ROOT" --out outputs --smoke
python verify.py "$ROOT" --out outputs
python provenance.py "$ROOT" outputs
python experiments.py "$ROOT" outputs
python first_layer.py "$ROOT" outputs
python first_layer.py "$ROOT" outputs/ten 10
python joint.py "$ROOT" outputs
python grouped_fusion.py "$ROOT" outputs
python diagnostics.py "$ROOT" outputs
python benchmark.py "$ROOT" outputs
python ../eeye_grouped_comparison.py "$ROOT" outputs/original_grouped.csv
python ../eeye_part3_comparison.py "$ROOT"
(cd outputs && python ../../eeye_epochs.py "$ROOT")
python paired_analysis.py outputs
python figures.py outputs figures
python pack_results.py outputs results.zip
```

## Reading the outputs

| Files in the numerical bundle | What they measure |
| --- | --- |
| `audit.json`, `source_hashes.json`, `splits.csv` | Corpus identity, checkpoint parity and historical group assignments |
| `historical.csv`, `historical_mlp_averages.csv`, `historical_runtime.csv` | Rescored individual prediction files versus historical summary or seed-average rows |
| `original_grouped.csv`, `eeye_epochs.csv` | Replay of the earlier 14-base ridge experiment and the compact ten-epoch model |
| `fusion.csv`, `epochs.csv`, `predictions.csv` | Full trained checkpoint with a refitted final head and optional projection |
| `joint.csv`, `joint_epochs.csv` | From-scratch, end-to-end trained CNN–MLP with and without an extra mask |
| `pilot*.csv`, `ten/pilot*.csv` | Three- and ten-epoch first-layer pilots. The ten-epoch directory includes per-sequence predictions |
| `grouped.csv`, `grouped_fusion.csv`, `grouped_fusion_splits.csv` | LOBO ridge and fresh fixed-encoder fusion, including nested sample-size sweeps |
| `paired.csv`, `*_summary.csv` | Base-weighted metrics, between-base SD, within-base seed SD and paired bootstrap intervals |
| `subgroups.csv`, `largest_errors.csv`, `stress.csv`, `ensemble.csv`, `benchmark.json` | Error strata, perturbations, three-seed disagreement and measured laptop performance |

MAE, RMSE, median absolute error and mean signed error are in diopters. Bias is prediction minus target. Within-tolerance columns are percentages. Fold averages weight the 14 bases equally. Seeds are paired training repetitions, not additional eyes. Local files with the `private_` prefix are intermediate tensors, projections or weights and are excluded by the archive allowlist.
