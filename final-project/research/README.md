# Reproduce the E-Eye study

There are two data sources. The portfolio archive supports reanalysis without private data. A pinned companion repository supports the new single-frame experiments. The private Part 3 bundle is needed to replay the original five-frame experiments. Keep all source images and private outputs outside the portfolio checkout.

## Tested CPU environment

Linux x86-64, Python 3.12.14, one PyTorch thread. From the portfolio root, create a virtual environment outside the repository. These commands use a fresh output directory so the supplied evidence remains available.

```bash
python3.12 -m venv /tmp/eeye-env
source /tmp/eeye-env/bin/activate
cd final-project/research
python -m pip install -r requirements.txt
git clone https://github.com/Kent0625/E-Eye-Hybrid-EPR-Pipeline.git /tmp/eeye-source
git -C /tmp/eeye-source checkout 43703be9a66325f0e15539ee8784a6b7c211d5c3
export OPENBLAS_NUM_THREADS=1
python -m unittest -v
python run.py /tmp/eeye-source /tmp/eeye-smoke --smoke
python run.py /tmp/eeye-source /tmp/eeye-run
python analyze.py /tmp/eeye-run /tmp/eeye-summary
python figures.py /tmp/eeye-run /tmp/eeye-figures
python four_block.py /tmp/eeye-source /tmp/eeye-four-smoke --smoke
python four_block.py /tmp/eeye-source /tmp/eeye-four
python transfer.py /tmp/eeye-source /tmp/eeye-transfer-smoke --smoke
python transfer.py /tmp/eeye-source /tmp/eeye-transfer
python benchmark.py /tmp/eeye-source /tmp/eeye-run /tmp/eeye-summary/deployment.csv
```

The transfer pilot downloads torchvision's checksum-verified MobileNetV2 ImageNet V2 weights. Exact timings depend on the hardware and process load. TorchScript requires a compatible PyTorch runtime. Image tensors are float32 in [0,1], shaped batch × frames × 1 × 16 × 16. Feature inputs are unstandardized and ordered as in data.py. The export contains its training-fold scaler. Its held-out model is for benchmarking only.

To regenerate only the archive tables without downloading any images, run the following in final-project/research with the environment above.

```bash
mkdir -p /tmp/eeye-archive
python -c "from analyze import archive; from pathlib import Path; archive(Path('/tmp/eeye-archive'))"
```

## Original five-frame corpus

Set EEYE_PART3 to the private directory containing simulation_output1 and results1. The archive comparison also requires OpenCV. Use a temporary output directory for the old epoch script, which writes to the current directory.

```bash
python -m pip install opencv-python-headless==4.13.0.92
python verify_part3.py "$EEYE_PART3" > /tmp/eeye-original-fusion.json
python ../eeye_part3_comparison.py "$EEYE_PART3"
python ../eeye_grouped_comparison.py "$EEYE_PART3" /tmp/eeye-original-folds.csv
epoch_script="$(realpath ../eeye_epochs.py)"
epoch_output="$(mktemp -d)"
(cd "$epoch_output" && python "$epoch_script" "$EEYE_PART3")
```

The compact multi-frame CNN runner also accepts the original corpus and two reviewed pixel-derived slope column names. It learns one embedding per frame and averages the five embeddings. Its compact encoder differs from the historical Keras SimpleCNN. Verify the original feature extractor, group identities, and clinical data permissions first. The loader checks split coverage and pixel duplicates. Run locally with `python run.py "$EEYE_PART3" /tmp/eeye-part3-new --corpus part3 --slope-columns "$SLOPE_MEAN" "$SLOPE_VAR"`. Omit --slope-columns to run the five-feature arms while F7 provenance is unresolved. The original corpus uses its sensor columns throughout, and the companion perturbation experiment is disabled for this adapter.

## Inspect the evidence

- results/companion/manifest.json records row-index split manifests, processed-data fingerprint, all configuration values and the export check. Indices refer to the pinned metadata order. Ground-truth values in predictions are synthetic. The artifact contains no eye photographs.
- results/companion/runs.csv has one row per fit. MAE, RMSE, median absolute error and signed bias are in D. Tolerance rates are percentages. R² is unitless. Ridge has one deterministic fit per fold. Epoch zero is the untrained network. The best validation checkpoint is restored before outer scoring.
- results/companion/epochs.csv.gz and predictions.csv.gz contain loss trajectories and held-out row-level predictions. robustness.csv holds challenge scores. results/transfer contains the separate pretrained-encoder experiment.
- results/summary includes the equal-group tables, paired differences, error and uncertainty summaries and timing comparison. Paired bootstrap endpoints are percentile limits. Sample standard deviations use one degree of freedom.
- [Audit](RESEARCH_AUDIT.md) · [Experiment plan](EXPERIMENT_PLAN.md) · [Experiment log](EXPERIMENT_LOG.md) · [Results](RESULTS_SUMMARY.md) · [Limitations](LIMITATIONS.md) · [Research references](LITERATURE.md)

## Build the portfolio

From the repository root with Node 22, run the same static build and asset-copy steps as Pages.

```bash
npm install --prefix /tmp/eeye-book mystmd@1.15.0
BASE_URL=/My_DS_Portfolio /tmp/eeye-book/node_modules/.bin/myst build --html
cp -R interactive _build/html/
python final-project/research/validate_site.py _build/html
```

The workflow deploys on a main-branch push or manual dispatch. Local verification does not require a deployment.

## Download source and evidence

- [Training runner](run.py) · [Shared loader and splits](data.py) · [Network and filter definitions](model.py) · [Configuration](config.json)
- [Analysis](analyze.py) · [Figure generator](figures.py) · [Verification script](verify_part3.py) · [Smoke tests](test_research.py)
- [Four-block fusion](four_block.py) · [Transfer pilot](transfer.py) · [CPU benchmark](benchmark.py)
- [Per-run metrics](results/companion/runs.csv) · [Split manifest](results/companion/manifest.json) · [Prediction rows](results/companion/predictions.csv.gz) · [Paired contrasts](results/summary/paired.csv)
- [Original comparison code](../eeye_part3_comparison.py) · [Historical fold CSV](../eeye_grouped_results.csv) · [Archived notebook](../eeye_part3.ipynb)
