# How the programmed filter and the fusion model work

## Phase narrative

The programmed neuron assigns negative weights to the upper eight rows of a 16 × 16 image and positive weights to the lower eight. A uniformly bright frame therefore contributes zero, while a brighter lower half gives a positive response. The weights stay fixed. Ridge regression learns how much that response adds to the five measured features.

The control repeats the procedure with centered random weights at seeds 7, 19 and 43. Each filter has the same norm as the written filter. All five ridge fits use the same split, training-only standardization, and penalty of 1.0. This design separates the effect of choosing a specific pattern from the effect of adding another feature.

## Deep learning reference

Part 3’s SimpleCNN encoder has four 3 × 3 convolution blocks with 32, 64, 128 and 128 filters, batch normalization, ReLU, and max pooling. It averages spatial features and then averages across the frames. A second branch processes the structured features through 64 and 32 units. The fused representation passes through 128 and 64 units before producing a scalar estimate in diopters.

The capstone trains SimpleCNN with Adam, learning rate 0.001, MAE loss, batches of 16, and early stopping on validation loss with patience 6. The standard configuration allows up to 34 epochs. This case study reuses the saved fusion predictions. The new experiment trains the ridge readouts on the same capstone split.


## Filter provenance

The filter is **hand-designed and implemented in LLM-assisted code**. Its definition is explicit: start with a 16 × 16 array of ones, set the upper eight rows to −1, and normalize to unit Euclidean norm. That gives upper weights of −1/16 and lower weights of +1/16. The original implementation provides no separate experiment in which an LLM independently discovered these weights.

## Weekly submission record

This phase narrative is reconstructed from the project artifacts. The group still needs to record the week or meeting date, contributors, discussion and decisions, and complete its Phase 3 peer evaluation using the course process.
