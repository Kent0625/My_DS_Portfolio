---
title: The Life of a Bill
description: "Modeling historical Philippine Senate bill status with XGBoost, with explicit attention to class imbalance and evaluation scope."
---

# The Life of a Bill

Can the early details of a Philippine Senate bill help explain its eventual status? This collaborative project studies historical legislative records and builds an XGBoost scenario explorer.

[Open the model](https://kent0625-life-of-a-bill.hf.space) · [Source and contributors](https://github.com/Kent0625/ML_FINAL_PROJECT)

## Problem

The project README reports that **92.8% of bills remain at First Reading**. A model that simply predicts the most common status can therefore appear accurate while saying little about the bills that progress.

The task groups legislative outcomes into First Reading, Second Reading, and Approved. It asks about patterns in historical records, not whether a bill deserves to pass.

## Data and approach

The source is the Philippine Senate Legislative Document Room, covering the 15th–18th Congresses. The project documents **7,506 scraped bills and 7,352 cleaned records**.

```{figure} ../assets/portfolio/senate-status.svg
:alt: Historical shares reported by the project: First Reading 92.8 percent, Second Reading 2.75 percent, Approved 4.45 percent.

Historical dataset proportions reported in the project README, not model predictions. All bars use the same 0–100% scale.
```

| Historical status | Reported share |
| --- | ---: |
| First Reading | 92.8% |
| Second Reading | 2.75% |
| Approved | 4.45% |

The current deployable training script combines subject-text TF-IDF with scope, days since the Congress's first recorded filing, author approval history, and committee approval history. It trains an XGBoost multiclass classifier.

The script constructs an equal-size sample from each class, then makes a stratified 80/20 train/holdout split with random seed 42. TF-IDF and author/committee approval-rate mappings are fitted on the training partition and reused on the holdout.

## Validation and tradeoffs

The earlier portfolio report lists **holdout macro-F1 of 0.51**. Treat that as a documented historical result: no saved prediction vector tying that rounded number to the current deployment artifact was verified for this redesign.

The current training script calculates macro-F1, balanced accuracy, accuracy, and holdout size when an artifact is rebuilt. Those artifact-specific metrics are the appropriate comparison for a deployed model.

- Balanced sampling changes the class proportions relative to the original dataset. Its holdout score does not describe performance at the historical prevalence without further evaluation.

- A random stratified holdout is not a forward-in-time or held-out-Congress test.

- Predictive associations do not establish that a committee, author, or topic causes a bill to advance.

- The scenario explorer is an educational historical-pattern tool, not an automated policy decision-maker.

## Artifacts

| Artifact | What to inspect |
| --- | --- |
| [Technical notebook](https://github.com/Kent0625/ML_FINAL_PROJECT/blob/main/Technical_Report.ipynb) | Original data analysis and modeling |
| [Training script](https://github.com/Kent0625/ML_FINAL_PROJECT/blob/main/train_model.py) | Current sampling, features, split, and metrics |
| [Project repository](https://github.com/Kent0625/ML_FINAL_PROJECT) | Senate source files, contributor list, and reproduction instructions |
| [Interactive model](https://kent0625-life-of-a-bill.hf.space) | Historical scenario exploration; the hosted app may need time to wake |

```{figure} ../assets/projects/legislative-ml-pubmat.png
:alt: Original Life of a Bill project poster.

Original collaborative project poster. Refer to the training script for the current deployment procedure.
```

**Collaboration:** The source repository credits Tagalog, Macalam, Ragot, Gier, Abris, Mendoza, and Dela Vega. It does not specify individual task ownership; this page does not assign it.
