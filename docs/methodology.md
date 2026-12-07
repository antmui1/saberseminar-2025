# Research methods

Anthony Mui’s presentation asks whether pitchers can change swing decisions through the sequence of pitches in a plate appearance. Two pitches can follow similar early paths and separate later. Baseball analysts call this effect **pitch tunneling**. The program tests whether information about earlier pitches improves the predicted probability of a swing.

## The original study and this run

In his August 24, 2025 presentation, Mui first estimated swing probability from the current pitch. He then added distances from earlier pitches and the batter’s earlier swing decisions. Slides 8–14 describe the trajectories, the two models, and the change in swing probability.

The presentation reported about 0.815 ROC AUC for the single-pitch model and 0.852 for the contextual model. Those numbers describe the original experiments. The repository report evaluates fitted checkpoints on a separate 2025 scoring population. [Full-study results](../reports/full-study/README.md)

A pitch can serve different purposes at different counts. A pitcher average can hide those differences. The report therefore compares model performance within each ball-strike count. A pitch-level prediction difference describes the recorded sequence. Estimating what would happen after a different pitch choice requires a causal study.

## Pitch trajectories

Statcast supplies velocity and acceleration in three directions. It also supplies the horizontal and vertical coordinates where the pitch crosses the plate. The program uses constant-acceleration equations to reconstruct 60 samples, one foot apart. The distance grid extends from −10 through 49 relative to the 50-foot tracking reference.

Each sample contains horizontal position, vertical position, and velocity toward the plate. A single-pitch model also receives the batter’s stance. These inputs describe the pitch after tracking. [Statcast field definitions](https://baseballsavant.mlb.com/csv-docs) · [Feature calculations](../saberseminar/pitch_features.py)

The program sorts pitches by game, plate appearance, and pitch number. It starts each history with the first **eligible** pitch in an appearance. An excluded pitch can make this starting point later than the first recorded pitch.

## Outcome definitions

| Target | Eligible pitches | Positive label or regression target |
| --- | --- | --- |
| Swing | All eligible tracked pitches | Swinging strike, blocked swinging strike, foul, foul tip, ball in play, foul bunt, missed bunt, or bunt foul tip. Other descriptions receive zero. |
| Contact | Swinging strike, blocked swinging strike, foul, foul tip, or ball in play | Foul and ball in play receive one. The other three descriptions receive zero, including foul tip. |
| Collision efficiency | Observed efficiency below 0.3001 | (Exit velocity − estimated plate speed) / (bat speed + estimated plate speed). |
| Launch angle | The collision-efficiency cohort with a measured launch angle | Launch angle in degrees. |
| Called strike | Ball or called strike with all nine forest inputs present | Called strike receives one. Ball receives zero. |

The code estimates plate speed from the velocity component toward the plate. It converts feet per second to miles per hour with a factor of 0.681818.

## Model inputs and architecture

A **long short-term memory network** (LSTM) processes a sequence in order. A **multilayer perceptron** (MLP) processes a fixed set of input values. A **checkpoint** stores a neural model’s weights from one training epoch.

| Model | Inputs and architecture |
| --- | --- |
| Four single-pitch LSTMs | Two LSTM layers process 60 samples. A linear layer combines the final state with stance. The regressors use 64 hidden units. The classifiers use 128 and dropout of 0.3 between layers. |
| Hierarchical LSTM | A 64-unit LSTM encodes each earlier trajectory. The model adds prior swing, contact, collision efficiency, launch angle, and stance. A 128-unit LSTM processes the ordered history. |
| Trajectory-difference MLP | The model subtracts up to 15 earlier trajectories from the current trajectory. It appends stance and the current trajectory, then pads the remaining inputs with zeros. |
| Swing-history MLP | The inputs contain the current baseline swing probability and up to 15 pairs. Each pair contains a change from an earlier baseline probability and the earlier observed swing. |
| Tunneling MLP | Each pair contains a 36-step trajectory distance and the earlier observed swing. The model also receives the current baseline swing probability. |
| Called-strike forest | A random forest uses 200 trees with maximum depth 10. Its inputs describe plate location, movement, strike-zone limits, and initial velocity. |

The three MLPs use hidden layers of 128 and 64 units, ReLU activations, and dropout of 0.2. The single-pitch classifiers return the probability of class one through softmax. The binary sequence models convert one output to a probability with a sigmoid function.

The hierarchical model uses every earlier eligible pitch. It encodes missing collision efficiency or launch angle as −1. The two history MLPs place recent pitches first after left padding. On the first eligible pitch, both can score the baseline with zero history. The hierarchical and trajectory-difference models require a prior pitch. [Model definitions](../saberseminar/pitch_models.py)

## Three distance measures

For each pair of pitches, the code calculates the horizontal and vertical separation at each sample. It integrates that separation with the trapezoidal rule.

| Output | Calculation over earlier eligible pitches |
| --- | --- |
| `mean_distance_30` | Mean of the pairwise distances over the first 30 samples. |
| `inverse_distance_30` | Sum of the reciprocals of those 30-sample distances. The denominator includes 0.000001. |
| `tunneling_score` | Sum of the pairwise distances over the first 36 samples. The tunneling MLP receives individual distances for up to 15 prior pitches. |

All three summaries require an earlier eligible pitch. Large inverse-distance sums can reflect closer paths, more prior pitches, or both.

## Seasons, training, and checkpoint selection

| Season | Use |
| --- | --- |
| 2024 | Fit four single-pitch models and both models that directly encode earlier trajectories. |
| 2023 | Fit the two history MLPs and the called-strike forest. The MLPs consume baseline predictions from the 2024 swing model. |
| 2025 | Score the selected models and evaluate predictions against recorded outcomes. |

The experiment is retrospective. In particular, the baseline that supplies the 2023 history features learned from the later 2024 season.

| Models | Validation split | Seed | Epoch limit | Batch size | Checkpoint criterion |
| --- | --- | ---: | ---: | ---: | --- |
| Collision efficiency / launch angle | 20% of pitches | 173 | 20 / 40 | 32 | Lowest mean squared error |
| Swing / contact | 20% of pitches | 173 | 20 / 20 | 128 / 32 | Lowest cross-entropy loss |
| Hierarchical / trajectory difference | 25% of plate appearances | 42 | 10 / 100 | 16 / 64 | Lowest binary cross-entropy loss |
| Swing history / tunneling | 20% of plate appearances | 42 | 20 / 20 | 64 | Highest ROC AUC |
| Called strike | 20% of takes, stratified by outcome | 42 | N/A | N/A | One forest fit |

The neural models use Adam at a learning rate of 0.001, except for the hierarchical model. That model uses AdamW at 0.001 with weight decay of 0.0001. It accumulates gradients over four batches. It reduces the learning rate when validation loss stalls and stops after five epochs without improvement.

Training selects checkpoints using the training-season validation splits. The program restores the selected weights before it supplies baseline predictions to another model. [Training loop](../saberseminar/training.py) · [Study definitions](../saberseminar/study.py)

## Evaluation

The five-way swing comparison includes pitches with predictions from all five models. It therefore excludes the first eligible pitch of each plate appearance. The separate outcome comparisons use the target populations in the table above.

- **Log loss** penalizes confident errors. A lower value means better probability estimates under this measure.
- **Brier score** is the mean squared difference between a predicted probability and the binary outcome. Lower is better.
- **ROC AUC** measures how often a model ranks a positive outcome above a negative one. Higher is better.
- **Calibration** compares mean predicted probability with observed frequency. A well-calibrated group with a 60% mean prediction has about 60% swings.
- **RMSE** and **MAE** measure regression error in the target’s units. Both reward smaller errors. **R²** compares squared error with predicting the evaluation population’s mean.

The evaluation script resamples whole games 1,000 times with seed 42. All models use the same game draws. It calculates percentile intervals for paired log-loss differences. The intervals describe variation across games with fixed weights. They exclude variation from fitting the models again. Count-specific rows give descriptive comparisons. [Evaluation script](../saberseminar/evaluation/study.py)
