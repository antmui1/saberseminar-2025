# Swing probability from one trajectory token per pitch

The current pitch supplies its own trajectory token. Each pitch token carries its tracked flight, batter stance, and pre-pitch ball-strike count. Each earlier token also carries the observed swing or take. To score pitch four, the model uses the fourth trajectory to query all four tokens. It predicts the fourth swing decision.

The model achieved **0.4347 log loss in 2025** and **0.4400 in 2026** on pitches with earlier history after training on 2021–2023. Adding stance, count, and earlier swing decisions improved log loss over trajectories alone by **5.88%** and **6.53%**, respectively. These comparisons measure the combined contribution of the added inputs.

## What enters the model

The study reconstructs 60 samples of horizontal position, height, and velocity toward the plate for each eligible pitch. Ten consecutive windows average six samples each. The resulting 30 values represent the trajectory. The model encodes the position of each token in the sequence and identifies the current token. The current decision stays masked. Each appearance begins a new sequence, with no limit on the number of earlier eligible pitches.

Four attention heads use the current token as their query. A feed-forward layer produces the swing probability. The first eligible pitch queries only itself. A standalone run scores the tokens directly with its own trained weights. The current path uses tracking through the plate region, so this is a retrospective probability. [Token implementation](../../saberseminar/pitch_tokens.py)

## Evaluation populations

A follow-up doubled the training budget for the models with stance, count, and earlier decisions. The extended pooled model reached **0.43215 log loss** on the 2026 pitches with history. The table below records the original training budget. [Longer-training results](longer-training/README.md)

The table shows the pooled 2021–2023 fit. For 2023, every row comes from the validation appearances used to select checkpoints. The 2024 table uses the original pitch-training eligibility and includes the two original swing-validation splits. The new models used 2024 only for evaluation. The 2025 and 2026 comparisons use the same pitch keys and outcomes as the earlier reports.

| Season | Population | Pitches | Log loss ↓ | ROC AUC ↑ | Accuracy | Sensitivity | Specificity | Precision | F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2023 | All eligible | 151,258 | 0.4494 | 0.8682 | 77.98% | 78.50% | 77.50% | 76.19% | 0.7733 |
| 2023 | First eligible pitch | 38,718 | 0.4977 | 0.7879 | 73.49% | 51.16% | 83.56% | 58.39% | 0.5454 |
| 2023 | With earlier pitches | 112,540 | 0.4328 | 0.8784 | 79.53% | 83.96% | 74.41% | 79.12% | 0.8147 |
| 2024 | All eligible | 741,838 | 0.4480 | 0.8689 | 78.01% | 78.28% | 77.76% | 76.43% | 0.7734 |
| 2024 | First eligible pitch | 190,749 | 0.5011 | 0.7895 | 73.24% | 50.33% | 84.05% | 59.83% | 0.5467 |
| 2024 | With earlier pitches | 551,089 | 0.4296 | 0.8803 | 79.66% | 84.08% | 74.59% | 79.16% | 0.8154 |
| 2024 | Original single-pitch validation | 148,368 | 0.4473 | 0.8695 | 78.10% | 78.32% | 77.90% | 76.59% | 0.7744 |
| 2024 | Original prior-model validation | 137,478 | 0.4310 | 0.8793 | 79.56% | 84.01% | 74.44% | 79.06% | 0.8146 |
| 2025 | All eligible | 752,683 | 0.4537 | 0.8652 | 77.58% | 78.54% | 76.72% | 75.51% | 0.7699 |
| 2025 | First eligible pitch | 193,874 | 0.5083 | 0.7809 | 72.61% | 50.59% | 83.00% | 58.42% | 0.5422 |
| 2025 | With earlier pitches | 558,809 | 0.4347 | 0.8775 | 79.31% | 84.38% | 73.55% | 78.39% | 0.8127 |
| 2026 | All eligible | 763,262 | 0.4572 | 0.8629 | 77.41% | 78.43% | 76.48% | 75.21% | 0.7679 |
| 2026 | First eligible pitch | 196,452 | 0.5068 | 0.7828 | 72.66% | 51.53% | 82.66% | 58.43% | 0.5477 |
| 2026 | With earlier pitches | 566,810 | 0.4400 | 0.8743 | 79.06% | 84.08% | 73.38% | 78.10% | 0.8098 |

A probability above 0.50 counts as a swing. Sensitivity measures the fraction of actual swings detected. Specificity measures the fraction of takes recognized. Full metrics include Brier score, average precision, balanced accuracy, confusion counts, and the observed and predicted swing rates. The count table evaluates pitches with history at every observed ball-strike count in 2025 and 2026. [All fits and populations](metrics.csv) · [Results by count](by-count.csv)

## Comparisons on the same pitches

| Model | History training | 2025 log loss | 2026 log loss |
| --- | --- | ---: | ---: |
| Trajectory tokens with stance, count, and past swings | 2021–2023 | 0.43472 | 0.44001 |
| Trajectory tokens with stance, count, and past swings | 2023 | 0.43493 | 0.43920 |
| Trajectories alone | 2021–2023 | 0.46190 | 0.47075 |
| Trajectories alone | 2023 | 0.46104 | 0.46996 |
| Earlier paths model with baseline probabilities | 2021–2023 | 0.43437 | 0.43941 |
| Earlier distance model with baseline probabilities | 2021–2023 | 0.43476 | 0.43850 |
| Original swing-history MLP | 2023 | 0.46459 | 0.46952 |

On 566,810 comparable pitches in 2026, the pooled fit improved log loss over the original swing-history MLP by **0.02951** (95% interval **0.02876 to 0.03032**). The earlier pooled distance model led the new pooled fit by **0.00152** (95% interval **0.00109 to 0.00195**). In 2025, the difference between those two pooled fits was **0.00004** in favor of the new model, with an interval spanning zero.

Within the new model family, the 2023-only fit had lower loss in 2026. The pooled fit detected more swings that year (84.08% versus 82.80%). The 2023-only fit recognized more takes (74.98% versus 73.38%). The comparison resamples games jointly 1,000 times with seed 42 and fixed fitted weights. Both scoring seasons had appeared in earlier experiments. [Paired comparisons](comparisons.csv) · [Earlier 2026 study](../2026/README.md)

## Reproduce the runs

The pooled models train on 2,096,001 pitches. The 2023-only models train on 603,377. All four use the same held-out 38,718 plate appearances from 2023 for checkpoint selection. Training uses seed 42, batches of 1,024, and 6,144 AdamW updates. The program evaluates validation log loss every 512 updates. The 2023-only fit with stance, count, and swing history selected update 4,608. The other three fits selected update 6,144.

Run these commands from the repository root with the existing Statcast snapshots and benchmark scores. Use new output directories for repeat runs.

```sh
python -m saberseminar.token_study train --input-dir runs/statcast-inputs --run-dir runs/trajectory-context-2021-2023 --variants trajectory_context
python -m saberseminar.token_study train --input-dir runs/statcast-inputs --run-dir runs/trajectory-context-2023 --variants trajectory_context --earlier-years
python -m saberseminar.token_study train --input-dir runs/statcast-inputs --run-dir runs/trajectory-only-2021-2023 --variants trajectory_only
python -m saberseminar.token_study train --input-dir runs/statcast-inputs --run-dir runs/trajectory-only-2023 --variants trajectory_only --earlier-years
python scripts/evaluate_trajectories.py --output-dir results/trajectory-tokens
```

For a single scoring season, use the standard token scoring command with either new training directory.

```sh
python -m saberseminar.token_study score --run-dir runs/trajectory-context-2021-2023 --input-dir runs/statcast-inputs --year 2026 --output-dir results/example-trajectory-2026
```

The evaluator writes one compressed pitch-level file per year and the aggregate tables linked above. The receipt records the selected updates, checkpoint hashes, input hashes, and row counts. [Run receipt](receipt.json) · [Evaluation code](../../scripts/evaluate_trajectories.py) · [Benchmark runs](../pitch-tokens/README.md)
