# Program guide

The original study uses two commands. `train` fits nine models from two input datasets. `score` loads a completed training run and predicts outcomes for another dataset. The `saberseminar-evaluate` command compares those predictions with the recorded outcomes.

## Installed commands

| Command | Purpose |
| --- | --- |
| `saberseminar train`, `saberseminar score` | Fit and score the nine notebook-derived models. |
| `saberseminar-evaluate` | Evaluate a scored season from the nine-model pipeline. |
| `saberseminar-tokens train`, `saberseminar-tokens score` | Fit and score the follow-up pitch-token models. |
| `saberseminar-evaluate-tokens` | Compare earlier pitch decisions, paths, and distance inputs. |
| `saberseminar-evaluate-trajectories` | Compare trajectory-token runs across seasons and evaluation populations. |
| `saberseminar-rank-pitchers` | Rank pitchers by probability-weighted chase and strike-take gain. |

Use `--help` on any command for its arguments. Relative paths start in your working directory. The report examples use paths relative to the repository root. [Pitch-token examples](../reports/pitch-tokens/README.md#reproduce-the-comparison) · [Research and code history](provenance.md)

## Install and check the package

1. Open a terminal in the repository root.
2. Create a virtual environment with Python 3.10 or later.
3. Activate the environment.
4. Install the package.

   ```sh
   python -m pip install .
   ```

5. Check the available options.

   ```sh
   saberseminar train --help
   saberseminar score --help
   ```

The package installs PyTorch, scikit-learn, NumPy, pandas, SciPy, matplotlib, joblib, and pybaseball. The command `python -m saberseminar` accepts the same arguments as `saberseminar`. [Package requirements](../pyproject.toml)

## Select input data

The default download requests a calendar year from Statcast. pybaseball applies its season dates and game-type filter. For the published run, the source included spring training, regular season, and postseason games.

Each input can use a date pair or a local CSV. Dates are inclusive. Use ISO dates in `YYYY-MM-DD` format. Local CSV files can use gzip compression and a `.csv.gz` extension. Supply complete plate appearances where possible.

| Input columns | Purpose |
| --- | --- |
| `game_pk`, `at_bat_number`, `pitch_number` | Unique pitch key and chronological order within an appearance. |
| `game_date`, `player_name`, `pitcher`, `batter`, `pitch_type`, `balls`, `strikes` | Identification, pitcher summaries, and comparisons by count. |
| `vx0`, `vy0`, `vz0`, `ax`, `ay`, `az`, `plate_x`, `plate_z` | Initial velocity, acceleration, and plate location for the trajectory calculation. |
| `stand`, `description` | Batter stance and the recorded pitch outcome. |
| `pfx_x`, `pfx_z`, `sz_top`, `sz_bot` | Movement and strike-zone limits. The forest also uses plate location and all three velocity components. |
| `launch_angle`, `launch_speed`, `bat_speed` | Launch angle, exit velocity, and bat speed for the regression targets. |
| `release_extension`, `release_speed` | Additional eligibility checks for training or scoring. |

Supply each listed column. The reader permits an absent `bat_speed` column and fills it with missing values. The collision-efficiency and launch-angle models still require eligible rows with measured bat speed. Extra source columns do not enter the fitted models.

The program excludes missing keys, incomplete motion measurements, missing outcomes, and unknown batter stances. It accepts only `L` or `R` for stance. It requires velocity toward the plate and a real solution for flight time across the sampled distance range. It rejects duplicate eligible pitch keys. It requires release extension for the 2024 training input and release speed for the scoring input.

## Train

| Option | Meaning |
| --- | --- |
| `--run-dir PATH` | Required. Use a new path for model files and training metrics. |
| `--pitch-dates START END` | Download data for single-pitch and prior-trajectory models. Default year is 2024. |
| `--pitch-csv PATH` | Use this CSV for those models in place of the download. |
| `--history-dates START END` | Download data for the history MLPs and forest. Default year is 2023. |
| `--history-csv PATH` | Use this CSV for those models in place of the download. |
| `--epochs N` | Set one positive epoch limit for every neural model. The forest uses trees. |
| `--device cpu` or `--device cuda` | Select the computation device. The default uses CUDA when available and CPU otherwise. |

Use this command for a full run with the default epoch limits. Each epoch processes the training subset once. The console reports validation loss after each epoch.

```sh
saberseminar train --run-dir runs/study
```

Training fits the 2024 models first. The 2024 swing checkpoint supplies the baseline for both 2023 history models. Training also fits a forest using balls and called strikes. Read `validation.csv` for the selected neural checkpoints and `called_strike_metrics.csv` for the forest.

## Score

| Option | Meaning |
| --- | --- |
| `--run-dir PATH` | Required. Use a completed training directory from a trusted source. |
| `--output-dir PATH` | Required. Use a new path for scored pitches, summaries, and diagnostics. |
| `--dates START END` | Download scoring data. Default year is 2025. |
| `--csv PATH` | Read this local scoring CSV in place of the download. |
| `--device cpu` or `--device cuda` | Select the scoring device. Scoring can use a different device from training. |

```sh
saberseminar score --run-dir runs/study --output-dir results/study
```

Scoring checks the run format and loads eight weight files. It also loads the forest with joblib. Only load a trusted forest because joblib can execute code during loading.

The program computes one trajectory per eligible pitch. It scores current pitches first, direct history models second, and both history MLPs next. It calculates called-strike probabilities only for rows with all nine forest inputs. The report writer then creates the derived estimates and summaries. [Output reference](outputs.md)

## Evaluate

Run the evaluation command after scoring.

```sh
saberseminar-evaluate results/study/scored_pitches.csv results/study/evaluation
```

The first argument is the scored CSV. The second argument is the destination for evaluation files. The script creates that directory if necessary. It replaces its own named output files when you repeat the command.

The script evaluates five swing models on a shared population. It also evaluates contact, called strikes, collision efficiency, and launch angle on their respective populations. The count table reports the same five models within each count. [Evaluation methods](methodology.md#evaluation)

## Diagnose a failed run

| Symptom | Action |
| --- | --- |
| Output directory already exists | Select a new training or scoring destination. |
| No eligible pitches or too few rows | Check dates, required fields, and the relevant target definition. Expand the sample if necessary. |
| Duplicate pitch key | Inspect all rows sharing the game, at-bat, and pitch number before selecting the correct record. |
| No finite validation metric | Check whether the validation sample contains both outcomes for ROC AUC. |
| Few eligible batted balls | Check the bat speed, exit velocity, and collision-efficiency fields. |
| CUDA unavailable | Use `--device cpu` or install a compatible CUDA build of PyTorch. |
| Unsupported run format or missing checkpoint | Select a complete training directory with a compatible `run.json` file. |
| Missing probabilities on first pitches | Check whether the model requires an earlier eligible pitch. |
| Statcast download fails | Retry the date window or supply local CSV files for the affected source. |

Training and scoring write temporary results before they publish the completed directory. After an interrupted run, start the command again with a new destination. The CLI provides no command to resume part of a training run.

## Locate or change an implementation

| File | Responsibility |
| --- | --- |
| [Command parser](../saberseminar/__main__.py) | Validates command options, date ranges, epochs, and device choice. |
| [Pipeline](../saberseminar/pipeline.py) | Loads inputs, sets default epochs, controls execution order, and saves or restores a run. |
| [Pitch features](../saberseminar/pitch_features.py) | Defines eligibility, outcomes, trajectories, and history features. |
| [Model definitions](../saberseminar/pitch_models.py) | Defines neural layers, history datasets, and the two sequence batch formats. |
| [Study setup](../saberseminar/study.py) | Selects target populations, builds datasets, fits the forest, and assigns predictions. |
| [Training loop](../saberseminar/training.py) | Creates splits, trains batches, measures validation performance, and selects weights. |
| [Scoring reports](../saberseminar/reports.py) | Calculates pitch effects, pitcher summaries, correlations, and the scatterplot. |
| [Evaluation script](../saberseminar/evaluation/study.py) | Creates held-out comparisons, game-level intervals, count tables, and calibration files. |

## Run the tests

1. Install the test dependencies.

   ```sh
   python -m pip install -e ".[test]"
   ```

2. Run the test suite.

   ```sh
   python -m pytest
   ```

The tests cover trajectory equations, history order, padding, label definitions, duplicate keys, training, checkpoint loading, scoring, and grouped outputs. They use synthetic pitches and require no Statcast download. [Tests](../tests)
