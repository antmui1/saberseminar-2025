# Output reference

Training saves fitted parameters and validation results in the run directory. Scoring saves predictions in the scoring directory. The evaluation script writes a separate set of tables for a season with recorded outcomes.

## Training directory

| File | Contents |
| --- | --- |
| `run.json` | Run format, input descriptions, raw and eligible row counts, prepared-data hashes, epoch limits, seeds, device, Python version, package versions, and code hash. |
| `<model>.pth` | Selected PyTorch weights for one neural model. Scoring requires all eight files. |
| `<model>_metrics.csv` | One row per completed epoch. `selected` identifies the checkpoint that training retained. |
| `validation.csv` | One selected row per neural model. Columns include training size, validation size, loss, and target-specific metrics. |
| `called_strike.joblib` | Fitted scikit-learn forest. |
| `called_strike_metrics.csv` | Validation precision, recall, F1, and sample counts for balls and called strikes. It also contains aggregate metrics. |

The checkpoint names are `collision_efficiency`, `launch_angle`, `swing`, `contact`, `hierarchical`, `trajectory_difference`, `swing_history`, and `tunnel_history`.

**Precision** is the fraction of predictions for a class that match that class. **Recall** is the fraction of actual members of a class the model identifies. **F1** is their harmonic mean. **Accuracy** is the fraction of correct classifications. The neural metrics use a probability threshold above 0.5 for accuracy.

## Scoring directory

| File | Unit | Contents |
| --- | --- | --- |
| `scored_pitches.csv` | Pitch | Eligible source fields, labels, probabilities, regression predictions, distances, and derived effects. |
| `grouped.csv` | Pitcher name and pitch type | Number of pitches and means of the model estimates. Groups require both fields. |
| `pitcher_correlations.csv` | Pitcher ID and pitch type | Spearman correlation between inverse distance and the signed swing-history adjustment. |
| `overall_correlation.csv` | Scoring sample | Sample size, Pearson correlation, Spearman correlation, and the Spearman p-value for the absolute adjustment. |
| `tunneling.png` | Scoring sample | Scatterplot of inverse distance against the absolute swing-history adjustment. The writer draws up to 2,000 pitches with seed 42. |
| `scoring.json` | Scoring job | Training directory name, training manifest, and scoring input description and hash. |

The pitcher correlation requires at least 100 pitches in the original group. It also requires at least ten complete pairs and variation in both measures. The overall correlation uses all complete pairs. The writer creates the scatterplot when at least one pair exists.

### Pitch-level columns

| Column | Meaning |
| --- | --- |
| `plate_speed`, `collision_efficiency` | Estimated speed toward the plate in mph and the observed collision-efficiency target. |
| `swing`, `contact` | Binary outcomes derived from `description`. Contact evaluation applies a separate eligibility filter. |
| `predicted_collision_efficiency`, `predicted_launch_angle` | Single-pitch regression estimates. Launch angle uses degrees. |
| `predicted_swing_prob`, `predicted_contact_prob` | Single-pitch probabilities. The contact model learned from eligible swing descriptions. |
| `predicted_swing_prob_hierarchical` | Next-swing probability from the preceding pitch sequence. |
| `predicted_swing_prob_trajectory_difference` | Swing probability from differences between current and previous trajectories. |
| `predicted_swing_prob_mlp` | Swing-history model probability. |
| `predicted_swing_prob_tunnel` | Tunneling model probability. |
| `predicted_ball_strike` | Probability of a called strike conditional on a take. The column contains missing values when a forest input is absent. |
| `mean_distance_30`, `inverse_distance_30`, `tunneling_score` | Three distinct summaries of separation from earlier trajectories. [Distance definitions](methodology.md#three-distance-measures) |

The first eligible pitch in each appearance lacks both direct sequence predictions and all three distance summaries. Both history MLPs can still score that pitch using their zero-padded inputs.

### Derived effects

Let **B** be the single-pitch swing probability, **H** the swing-history probability, and **T** the tunneling probability. Let **C** be the contact probability and **K** the called-strike probability conditional on a take.

| Column | Calculation | Interpretation |
| --- | --- | --- |
| `history_diff` | H − B | Change in swing probability under the swing-history model. |
| `tunneled_diff` | T − B | Change in swing probability under the tunneling model. A value of 0.04 represents four percentage points. |
| `swstr_diff` | (T − B) × (1 − C) | Estimated change in swinging-strike probability under the study’s contact adjustment. |
| `oswing` | (1 − K) × H | Estimated swing probability weighted by the forest’s ball probability. |
| `cs` | K × (1 − H) | Estimated take probability weighted by the forest’s called-strike probability. |
| `expected_launch_speed` | r + predicted collision efficiency × (plate speed + r) | Predicted exit velocity in mph for the fixed reference bat speed r = 69.48015495800347 mph. |

The `grouped.csv` means use available values in each column. A group’s total pitch count can exceed the number of valid sequence predictions.

## Evaluation directory

| File | Contents |
| --- | --- |
| `swing-comparison.csv` | Same-pitch log loss, Brier score, ROC AUC, observed swing rate, mean prediction, and paired gain against the single-pitch model. |
| `swing-by-count.csv` | Sample size, observed rate, model losses, and tunneling gains at each observed ball-strike count in the common sample. |
| `tunnel-vs-history.csv` | Direct log-loss comparison between the tunneling and swing-history models with a game-bootstrap interval. |
| `calibration.csv` | Count, mean prediction, and observed swing rate in each occupied probability bin for each model. |
| `swing-calibration.png` | Calibration curves for bins with at least 100 predictions. The dashed diagonal represents perfect calibration. |
| `other-outcomes.csv` | Binary metrics for contact and called strikes. Regression metrics cover collision efficiency and launch angle. |

The evaluation scripts also report average precision, accuracy, balanced accuracy, sensitivity, specificity, precision, F1, and all four confusion counts. They classify a probability above 0.50 as positive. A probability of exactly 0.50 counts as negative. An empty cell denotes an undefined metric or a metric for a different target type.

The published study also includes the selected training metrics, all epoch curves, and a receipt identifying its model code and data. [Report and downloadable tables](../reports/full-study/README.md)
