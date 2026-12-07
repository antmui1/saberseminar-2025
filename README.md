# SaberSeminar 2025

Train pitch-level and plate-appearance models on MLB Statcast data, then estimate how a batter's swing probability changes when earlier pitches are included. The package writes one scored row per eligible pitch and aggregates the results by pitcher and pitch type.

The methods guide describes the nine models, the eligible pitches for each outcome, the validation splits and the meaning of the reported probability changes. [Methods and output definitions](docs/methodology.md)

## Run the analysis

Install the project in a Python 3.10+ virtual environment from the repository root.

```sh
python -m pip install .
```

For a short run, use one day from each season and one training epoch per neural model.

```sh
saberseminar train --run-dir runs/example --pitch-dates 2024-06-10 2024-06-10 --history-dates 2023-06-10 2023-06-10 --epochs 1
saberseminar score --run-dir runs/example --dates 2025-06-10 2025-06-10 --output-dir results/example
```

For the full study, omit the date and epoch overrides. Training uses 2024 for the single-pitch and trajectory-sequence models and 2023 for swing history and called strikes. Scoring defaults to 2025. This is a retrospective comparison. The history models use a baseline fitted on the later 2024 season. Full seasons require substantially more memory and training time. CUDA is selected automatically when available. Use `--device cpu` to select the CPU.

To use local Statcast exports, supply `--pitch-csv` and `--history-csv` during training and `--csv` during scoring. CSVs use Baseball Savant's column names, with one row per game, at-bat and pitch number. The 2024 training data must include bat tracking for collision efficiency. The 2023 history data can omit `bat_speed`. Supply whole plate appearances when possible because sequence models use earlier observed swing outcomes. Choose new run and output directories for each invocation. Score with a training run you trust because the saved scikit-learn forest uses joblib serialization.

## Experiments

| Model | Inputs and target |
| --- | --- |
| Single-pitch LSTMs | Sampled x position, z position and y velocity at 60 points, plus batter stance. Separate models estimate collision efficiency, launch angle, swing and contact. |
| Hierarchical LSTM | Prior pitch trajectories, outcomes and stance predict a swing on the next pitch. |
| Trajectory-difference MLP | Flattened differences from up to 15 prior trajectories, stance and the current trajectory predict swing. |
| Swing-history MLP | Changes in baseline swing probability and prior observed swings adjust the current pitch's baseline. |
| Tunneling MLP | Pairwise x/z trajectory distances over the first 36 sample points replace the probability differences in the swing-history model. |
| Called-strike forest | Nine location, movement, zone and velocity measurements predict a called strike on a taken pitch. |

Both batted-ball regressions use observed collision efficiency below 0.3001. The contact classifier uses the study's five swing descriptions and labels fouls and balls in play as contact. Sequence validation holds out entire plate appearances. The two history MLPs select weights by validation ROC AUC. The other neural models use validation loss.

## Results

- `run.json`, `validation.csv` and the per-model metrics record the training inputs, settings and selected epochs. The run directory also contains the eight neural checkpoints and fitted forest.
- `scored_pitches.csv` contains predictions and retrospective changes in swing and swinging-strike probability. The first eligible pitch of each appearance has no prior-trajectory prediction. The history MLPs can still score it using zero-padded history.
- `grouped.csv` contains pitcher and pitch-type means and pitch counts. The correlation tables and scatterplot compare the swing-history model's change against inverse 30-step trajectory distance. The final tunneling model uses raw 36-step distance, reported separately.

To compare all five swing models on the same held-out pitches and evaluate the four other outcomes, run the study report script on the scoring CSV.

```sh
python scripts/evaluate_study.py results/example/scored_pitches.csv results/example/evaluation
```

The script writes binary and regression metrics, calibration data and a calibration plot. It also compares predictions within each ball-strike count and directly measures the difference between the tunneling and swing-history models. For each swing model, it reports the paired log-loss improvement over the single-pitch model with a 95% interval from 1,000 game-level bootstrap samples.

Run the regression tests from the project root.

```sh
python -m pip install -e ".[test]"
python -m pytest
```
