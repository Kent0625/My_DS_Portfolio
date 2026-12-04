# Fusion architecture, programmed weights and experimental controls

The historical Keras SimpleCNN was described as four convolution blocks with 32, 64, 128 and 128 channels, batch normalization, ReLU and max pooling. It averaged image features across frames, processed measurements through layers of 64 and 32 units, then used a fused 128/64-unit head. The reported training budget was Adam at 0.001, MAE loss, batch size 16, up to 34 epochs and validation patience six. These details come from the archived design narrative. Its training graph and checkpoints were unavailable for replay. [Archived design](https://github.com/Kent0625/My_DS_Portfolio/blob/7d84ff504ab08a70d527655c535eab28bc466773/final-project/eeye-design.md)

## Compact research implementation

```{figure} ./research/figures/architecture.svg
:alt: Compact CNN–MLP with a parallel programmed or random spatial projection.

Compact CNN–MLP with a parallel programmed or random spatial projection.
```

Two stride-two 3 × 3 convolutions with four and eight channels and ReLU map each frame to a 16-unit embedding. The model averages embeddings over time. Twelve ReLU units encode standardized descriptors. A separate scalar spatial projection can join the two embeddings. A 24-unit ReLU head and a linear unit predict spherical equivalent. The companion's single frame uses the same time axis as the five-frame input adapter.

For a normalized 16 × 16 mean image $I$, the filter response is

$$
s(I)=\sum_{r,c}w_{rc}I_{rc}, \qquad
w_{rc}=\begin{cases}-1/16 & r<8,\\+1/16 & r\geq8.\end{cases}
$$

Rows are zero-indexed. The weights sum to zero and have unit Euclidean norm. The response measures a brightness difference between image halves. It need not isolate the pupil or generalize to a rotated camera. In fusion the prediction is $h([z_{CNN},z_{MLP},s(I)])$. The image branch can learn a similar contrast independently.

```{figure} ./research/figures/filters.svg
:alt: The random and programmed controls contain the same 128 positive and 128 negative coefficients.

The random and programmed controls contain the same 128 positive and 128 negative coefficients.
```

## Comparisons and training

Ridge with penalty one, descriptor MLP, image-only CNN, five- and seven-descriptor fusion estimate the value of each input path. For the primary comparison, a seed-specific permutation of the programmed weights yields a fixed random projection with identical sparsity, norm, mean, coefficient histogram and parameter count. Both extended models have 3,473 coefficients, of which 3,217 train. The filter scale and input normalization match, while naturally different responses are retained. Plain five-descriptor fusion has 3,193 trainable coefficients.

Initialization comparisons use the same extended network and change only the spatial layer. Compare He normal, Xavier normal, a shuffled programmed pattern and the programmed pattern itself, with all spatial weights trainable. Frozen random and programmed arms separately assess fixed feature extraction. Each seed pairs downstream starting weights and batch order for equal-width networks.

The loss is $n^{-1}\sum_i |\hat y_i-y_i|$. Adam uses a constant learning rate of 0.003 and batches of 64 for at most 18 epochs. Training and grouped validation loss are recorded at epoch zero and after each epoch. Selection restores the lowest validation MAE, with patience five. Fixed limits, early stopping and a small model control compute. No learning-rate search was performed. [Experiment plan](./research/EXPERIMENT_PLAN.md) · [Research basis](./research/LITERATURE.md)
