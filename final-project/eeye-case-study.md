# E-Eye pupil localization with programmed CNN weights

Can a neural network locate the pupil more reliably if its starting weights already recognize a dark disk surrounded by a brighter ring? E-Eye needs a reliable pupil center before it can crop infrared eye images for further analysis. This case study tests that first step. [Open the executed notebook](./eeye_pupil_localization.ipynb).

## Method

We sampled eight frames from each of 66 Labelled Pupils in the Wild (LPW) videos. Sixteen participants supplied 384 training frames. Six different participants supplied 144 test frames. Three convolution filters encode dark disks of different sizes. We compared freezing these weights, fine-tuning them, training the same network from random weights, and running E-Eye’s existing Hough-circle detector. Both trained models used Adam for 12 epochs at a learning rate of 0.002, with three paired training seeds.

## Results

A hit means the predicted center fell within 20 pixels of the annotation in the original 640 × 480 image. Each test participant contributes equally. A missing detection counts as a miss.

| Method | Original | Half contrast | Blur |
| --- | ---: | ---: | ---: |
| Programmed weights, fine-tuned | 46.30% | 46.06% | 47.22% |
| Random weights, trained | 38.43% | 38.43% | 40.97% |
| Programmed weights, frozen | 36.81% | 36.81% | 39.58% |
| E-Eye Hough detector | 24.31% | 4.86% | 0.00% |

## Conclusion and reflection

Writing the pupil pattern into the starting weights improved the original-image hit rate by **7.87 percentage points** over random initialization on this split. Fine-tuning mattered: the frozen pattern alone missed nearly two thirds of centers. The notebook shows a representative hit and miss with the reference center marked.

The frozen model also processed 146 E-Eye device frames. This confirms it can read the device format. Measuring localization accuracy on E-Eye recordings requires independent center annotations. Estimating refractive error would require separate clinical reference measurements.

## Data and code

The notebook includes the experimental settings, plots, and per-seed ranges. The companion Python script runs the comparison and supports single-image inference. [Project source](https://github.com/Kent0625/My_DS_Portfolio/tree/main/final-project).

Eye-image examples are from Tonsen, Zhang, Sugano, and Bulling’s LPW dataset, distributed under CC BY-NC 3.0, with prediction overlays added. [LPW paper](https://doi.org/10.1145/2857491.2857520) · [Dataset](https://doi.org/10.18419/darus-3237) · [Weight-space programming research](https://rikiyat.github.io/blog/weight-space-programming/).
