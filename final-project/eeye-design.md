# Where the programmed weights enter the CNN–MLP

The original Part 3 model applies a shared CNN to five 96 × 96 grayscale frames. Four convolution blocks use 32, 64, 128 and 128 channels, batch normalization, ReLU and pooling. Spatial and temporal averaging produce one sequence representation. A 64-unit image embedding joins a 32-unit structured embedding. The fusion head has 128 and 64 units followed by a scalar regression output in diopters.

![Capstone data flow, actual fusion architecture and vertical 16-by-16 mask](./research/figures/design.svg)

## Two distinct kinds of programmed weights

For the **fixed full-frame feature**, each image is reduced to 16 × 16. Every upper-half pixel has weight −1/16, and every lower-half pixel has weight +1/16. For a frame average $I$, the scalar is $s=\sum_{ij}W_{ij}I_{ij}$. A matched random mask has the same dimensions, zero mean and unit norm. Both responses receive training-set scaling. The weights are hand-designed and implemented with AI assistance.

For the **first-convolution experiment**, two of the 32 actual 3 × 3 filters start as opposite vertical gradients. Each has zero middle row and opposite top and bottom rows, scaled to unit norm. The matched pair uses random zero-mean unit-norm filters. The other 30 filters retain their paired Xavier draws. A frozen variant holds the two weights fixed throughout training. Whole-layer He and Xavier initializers provide conventional references.

## Controlled training

| Experiment | Comparison and training budget | Evaluation |
| --- | --- | --- |
| Frozen trained Part 3 graph | Refit the final output, with or without one fixed/trainable mask. The added coefficient starts at zero. Adam 0.001, batch 64, maximum 15 epochs, patience 4. | Historical grouped validation chooses the epoch, including epoch zero. |
| End-to-end fusion | Reset the network and train all ordinary CNN and MLP weights with no branch, matched random or programmed fixed projection. Adam 0.001, batch 16, three epochs. | Same 64 training and 32 validation sequences for all arms. Score the chosen epoch on 416 sequences. |
| First-layer initialization | Reset the same full graph, pair shuffles and dense weights, and train for ten epochs. Adam 0.001, batch 16, MAE loss, dropout 0.2 in each branch. | Record the initial point and every epoch. Choose the test checkpoint on validation MAE. |
| Base-level generalization | Hold one base out. Ridge uses a fixed penalty of 1. F7 fusion uses a shared untrained frozen CNN and learns its dense blocks, with a distinct inner validation base. Adam 0.001, batch 128, up to eight epochs, patience 3. | Score all 14 outer bases. No checkpoint trained on an outer base is reused. |

Seeds 7, 19 and 43 are paired across arms. The frozen random CNN in the grouped experiment has one common initialization (seed 101). That experiment measures variation in the dense model's training and in the matched random projections. Separate nested training subsets test sequence count and base diversity. The [plan](https://github.com/Kent0625/My_DS_Portfolio/blob/eeye-research-improvement-20261205/final-project/research/EXPERIMENT_PLAN.md) and [source code](https://github.com/Kent0625/My_DS_Portfolio/tree/eeye-research-improvement-20261205/final-project/research) specify each experiment.

## Phase narrative

A zero starting coefficient makes the checkpoint's epoch-zero output identical across arms. It tests whether training discovers a useful correction. The from-scratch ablation allows the CNN and structured features to adapt together. Keeping those questions separate prevents a result for a simple ridge feature from being attributed to the capstone network.

[Results and discussion](./eeye-results.md)
