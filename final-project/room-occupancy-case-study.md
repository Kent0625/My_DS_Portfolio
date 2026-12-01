---
title: "Can 100 labeled readings teach a network when a room is occupied?"
slug: room-occupancy-case-study
---

# Can 100 labeled readings teach a network when a room is occupied?

An occupancy sensor can help a building decide when to run lights or ventilation. A false alarm can keep equipment running in an empty room. A missed detection could switch it off while someone is still there. This case study asks whether a small neural network can learn that distinction from 100 labeled examples. [Read the executed notebook](./room_occupancy.ipynb).

## Background and objectives

Light responds quickly when someone switches it on. CO₂ can remain elevated after people leave. A feedforward neural network can learn how much weight to give each signal and when their combination warrants an alert. Its single hidden layer is small enough to inspect every weight. The study compares learned weights with a hand-programmed rule, isolates the contribution of CO₂, and checks how much the result changes with the random seed.

## Data and methodology

The UCI Occupancy Detection dataset contains readings from one office. Timestamped photographs provided the occupancy labels. The model takes temperature, relative humidity, light, CO₂, and humidity ratio as inputs. Timestamps determine which readings belong in each test period. Removing 644 readings from a date shared with the training file leaves 2,021 earlier and 9,752 later test readings. The 100-row training sample contains 79 empty and 21 occupied readings. [Dataset and collection method](https://doi.org/10.24432/C5X01N).

Both networks use the same fixed input scaling, two hidden ReLU units, and a sigmoid output. The programmed weights combine light with CO₂ above 450 ppm. A light-only comparison sets that CO₂ contribution to zero. The trained network learns all 15 parameters by minimizing binary cross-entropy with stochastic gradient descent for 100 epochs, one reading per update, at a learning rate of 0.03. All three models classify a reading as occupied at a probability of 0.5 or higher.

## Results and discussion

The later period tests performance on dates after training. Of its 9,752 readings, 2,049 were occupied. F1 summarizes the balance between precision and recall for the occupied class.

| Model | Accuracy | Occupied F1 | False alarms | Missed occupied readings |
| --- | ---: | ---: | ---: | ---: |
| Light only | 95.93% | 0.9115 | 393 | 4 |
| Programmed light and CO₂ | 95.55% | 0.9041 | 430 | 4 |
| Trained network, reference run | 97.44% | 0.9424 | 245 | 5 |

The trained network produced **185 fewer false alarms** than the programmed network at the cost of one extra missed occupied reading. Adding CO₂ to the light-only rule produced 37 extra false alarms on these dates and caught no additional occupied readings. Light alone had the highest F1 on the earlier dates (0.9757).

The trained model’s advantage depended on how training started. With the original 100 readings held fixed, only four of nine training seeds beat the programmed model on later-period F1. One seed detected zero occupied readings in both periods. The notebook includes both periods’ confusion counts and the separate experiment that varies the training sample.

## Conclusion and reflection

The strongest result from this office was how well light alone worked. It gave the neural networks a simple benchmark to beat and revealed the cost of adding CO₂ with a fixed positive weight. A second lesson was that one successful training run can overstate what 100 labels support.

For a building operator, five consecutive missed readings and five isolated misses could have different consequences. A next study could measure the duration of errors, validate on additional rooms, and use separate validation dates to choose the alert threshold. Estimating energy savings would require power measurements.

## References and code

- Luis Candanedo, *Occupancy Detection* (2016). [UCI Machine Learning Repository](https://doi.org/10.24432/C5X01N).
- The manually assigned weights draw on the idea of writing network parameters directly. [Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/).
- The notebook implements the network and gradient updates in Python. Tables use pandas and charts use Matplotlib. [Python](https://docs.python.org/3/) · [pandas](https://pandas.pydata.org/docs/) · [Matplotlib](https://matplotlib.org/stable/) · [Jupyter](https://jupyter.org/).
- The notebook includes the data-loading code, training procedure, and saved outputs. [Project files on GitHub](https://github.com/Kent0625/My_DS_Portfolio/tree/main/final-project).
