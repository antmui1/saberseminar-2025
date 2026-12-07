# How the study measures pitch tunneling

The study asks whether earlier pitches in a plate appearance help explain the batter’s swing decision on the current pitch. It compares five swing models against the swing recorded by Statcast. Collision efficiency, launch angle, contact and called strikes are separate outcomes.

## Which pitches enter the models?

Each row is identified by game, at-bat and pitch number. The pipeline sorts on those fields, checks for duplicate keys and removes pitches missing the tracking measurements, description or batter stance required for a valid trajectory. Pitch-model training also requires release extension. Scoring requires release speed. A plate appearance’s history starts at its first **eligible** pitch, which can be later than its first recorded pitch. Baseball Savant documents the source fields. [Statcast CSV definitions](https://baseballsavant.mlb.com/csv-docs)

| Outcome | Training population and definition |
| --- | --- |
| Swing | All eligible pitches. Swing includes swinging strikes, blocked swinging strikes, fouls, foul tips, balls put in play, foul bunts, missed bunts and bunt foul tips. Other descriptions receive zero. |
| Contact | Swinging strike, blocked swinging strike, foul, foul tip and ball put in play are the five eligible descriptions. Foul and ball put in play receive one. In this study, a foul tip receives zero. |
| Collision efficiency | Rows with measured exit velocity and bat speed and a computed efficiency below 0.3001. The target is (exit velocity − estimated plate speed) / (bat speed + estimated plate speed). |
| Launch angle | The same collision-efficiency cohort with a recorded launch angle, measured in degrees. |
| Called strike | Takes labeled ball or called strike with all nine forest inputs present. The forest estimates the probability of a called strike conditional on a take. |

## How pitch history enters

The pipeline reconstructs 60 samples of horizontal position, vertical position and velocity toward the plate using the recorded velocity, acceleration and plate crossing location. The single-pitch models add batter stance to the trajectory representation. They use information recorded during the pitch. [Trajectory implementation](../saberseminar/pitch_features.py)

| Swing model | Information available to it |
| --- | --- |
| Single-pitch LSTM | Current trajectory and batter stance. This is the reference for changes in swing probability. |
| Hierarchical LSTM | The sequence of earlier eligible trajectories, swing and contact labels, collision efficiencies, launch angles and stances. It predicts the next swing from that history. |
| Trajectory-difference MLP | Current trajectory and stance, plus differences from the trajectories of up to 15 earlier eligible pitches. |
| Swing-history MLP | Current single-pitch swing probability, differences from earlier baseline probabilities, and earlier observed swings. |
| Tunneling MLP | Current single-pitch swing probability, pairwise trajectory distances to earlier pitches, and earlier observed swings. |

For the tunneling MLP, each pairwise distance integrates the x/z separation across the first 36 trajectory samples. Up to 15 previous pitches enter the MLP. The exported `tunneling_score` sums distances to **all** earlier eligible pitches in the appearance, so it also varies with the amount of history. Two other columns describe the first 30 samples. `mean_distance_30` averages pairwise integrated distances and `inverse_distance_30` sums their reciprocals with a small stabilizing constant. A larger inverse score can reflect closer trajectories, more prior pitches, or both.

## Training and evaluation

The 2024 data fit the single-pitch models and the two models that directly encode prior trajectories. The 2023 data fit the called-strike forest and the two history MLPs. Those MLPs consume baseline swing probabilities produced by the 2024 model. The 2025 scoring data are held out from all fitting and checkpoint selection.

Single-pitch models use an 80/20 pitch split. The called-strike forest uses an 80/20 split stratified by outcome. The two trajectory-sequence models hold out 25% of plate appearances, and the two history MLPs hold out 20%. The history MLPs select the checkpoint with the highest validation ROC AUC. The other neural models select the lowest validation loss. The hierarchical model can stop early after five epochs without improvement. [Training implementation](../saberseminar/training.py)

First eligible pitches have no hierarchical or trajectory-difference prediction. A fair five-way comparison therefore uses only pitches scored by all five models. Log loss rewards assigning a high probability to the outcome that happened, and penalizes confident errors. Brier score measures squared probability error. Lower values are better for both. ROC AUC measures how often a swing receives a higher score than a take. A calibration plot compares predicted probabilities with observed swing rates.

## Reading the exported effects

| Column | Interpretation |
| --- | --- |
| `history_diff` | Swing-history probability minus the single-pitch probability. |
| `tunneled_diff` | Tunneling-model probability minus the single-pitch probability. A value of 0.04 means the model assigned four percentage points more swing probability. |
| `swstr_diff` | Tunneling probability change multiplied by one minus modeled contact probability. |
| `oswing`, `cs` | Products of the history model’s swing or take probability with the forest’s conditional ball or called-strike probability. |
| `expected_launch_speed` | Predicted exit velocity computed from modeled collision efficiency, plate speed and the study’s fixed reference bat speed of 69.48 mph. |

These differences compare model predictions on the same recorded pitch. A causal estimate of changing pitch order would require a design that accounts for why the pitcher selected that sequence. The correlation CSVs pair the 30-step inverse-distance score with the **swing-history** model’s adjustment. The overall table uses the absolute adjustment, while the pitcher and pitch-type table uses its signed value. [Scoring formulas](../saberseminar/reports.py)
