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

## Capstone Part 3: estimating simulated refractive error

The capstone’s `E-Eye_Part3_CNN_MLP.ipynb` combines an image branch with a structured-feature branch to estimate spherical equivalent in diopters (D). Its `GROUNDED_DATA.csv` contains 59 measurement rows and has no spherical-equivalent target column. The labeled experiment uses `simulation_output1/data.csv` and its 15,000 generated frames. The saved split assigns 10 base images to training (2,138 sequences), two to validation (446), and two to testing (416).

To test a directly written image weight pattern, we resized each frame to 16 × 16 and assigned positive weights to its bottom half and negative weights to its top half. The simulator encodes refractive direction through crescent brightness. We averaged the filter response over five frames and added it to the five capstone features (working distance, pupil diameter mean and variance, and brightness mean and variance). Each comparison used the same training-only standardization and ridge regression. Three random filters were centered and scaled to the same norm. The full CNN–MLP rows below use the capstone’s saved test predictions.

| Method | Test MAE (D) | Within 0.50 D |
| --- | ---: | ---: |
| Five structured features alone | 1.4695 | 37.98% |
| Five features plus written image filter | 0.9403 | 32.69% |
| Five features plus random filter (range across three seeds) | 1.4685–1.4726 | 34.13–37.98% |
| Saved SimpleCNN + MLP, five features | 0.3163 | 80.05% |
| Saved SimpleCNN + MLP, seven features including crescent slope | 0.2528 | 84.13% |

The written filter reduced mean absolute error by 0.5292 D, yet fewer predictions fell within half a diopter. The full fusion model performed better on both measures. Only two base images contributed to this simulated test set. Clinical accuracy would require independently measured refraction on actual device recordings.

To reproduce the comparison, pass the path to the original Part 3 folder as the script’s argument. It uses the saved `results1/splits.csv` and checks `results1/fusion_test_predictions.csv` against the test labels. [Part 3 comparison script](https://github.com/Kent0625/My_DS_Portfolio/blob/main/final-project/eeye_part3_comparison.py).

## Data and code

The notebook includes the experimental settings, plots, and per-seed ranges. The companion Python script runs the comparison and supports single-image inference. [Project source](https://github.com/Kent0625/My_DS_Portfolio/tree/main/final-project).

Eye-image examples are from Tonsen, Zhang, Sugano, and Bulling’s LPW dataset, distributed under CC BY-NC 3.0, with prediction overlays added. [LPW paper](https://doi.org/10.1145/2857491.2857520) · [Dataset](https://doi.org/10.18419/darus-3237) · [Weight-space programming research](https://rikiyat.github.io/blog/weight-space-programming/).
