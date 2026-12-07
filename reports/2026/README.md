# How much better were the swing predictions in 2026?

The best swing model from 2025 retained most of its advantage in 2026. Its log loss was **6.53% lower** than the original swing-history MLP's on the same 566,810 pitches. The corresponding reduction in 2025 was 6.97%. The model uses pitch paths and tunneling distances, with 2023 history training and a frozen 2024 baseline.

At the fixed 0.50 threshold, accuracy rose from **77.27% to 79.12%**. The token model identified 14,198 more takes and missed 3,686 more swings. That gave it **10,512 more correct calls**, or about 19 per 1,000 pitches. Compared with the single-pitch LSTM, it reduced log loss by 11.76%.

## All nine swing models

Each row uses the same pitches and observed decisions. The swing rate was 53.02%. All token models read the full tracked current pitch. Their probabilities describe recorded pitches retrospectively.

| Model | Pitches | Log loss ↓ | Brier ↓ | ROC AUC ↑ | Accuracy | Sensitivity | Specificity | Precision | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Tokens with paths and distances, 2021–2023 | 566,810 | 0.4385 | 0.1432 | 0.8754 | 79.13% | 84.89% | 72.63% | 77.78% | 0.8118 |
| Tokens with paths and distances, 2023 | 566,810 | 0.4389 | 0.1432 | 0.8753 | 79.12% | 81.29% | 76.68% | 79.73% | 0.8050 |
| Tokens with paths, 2021–2023 | 566,810 | 0.4394 | 0.1434 | 0.8747 | 79.12% | 83.61% | 74.06% | 78.44% | 0.8094 |
| Tokens with decisions, 2021–2023 | 566,810 | 0.4415 | 0.1441 | 0.8731 | 78.94% | 82.88% | 74.49% | 78.57% | 0.8067 |
| Swing-history MLP | 566,810 | 0.4695 | 0.1546 | 0.8542 | 77.27% | 82.52% | 71.35% | 76.47% | 0.7938 |
| Tunneling MLP | 566,810 | 0.4728 | 0.1555 | 0.8526 | 77.20% | 82.56% | 71.14% | 76.35% | 0.7934 |
| Single-pitch LSTM | 566,810 | 0.4973 | 0.1643 | 0.8358 | 76.06% | 78.66% | 73.13% | 76.77% | 0.7770 |
| Trajectory-difference MLP | 566,810 | 0.5449 | 0.1827 | 0.7973 | 73.18% | 81.35% | 63.97% | 71.82% | 0.7629 |
| Hierarchical LSTM | 566,810 | 0.6804 | 0.2438 | 0.5812 | 55.80% | 66.81% | 43.38% | 57.12% | 0.6158 |

**Sensitivity** measures the fraction of actual swings the model detected. **Specificity** measures the fraction of actual takes it recognized. **Precision** measures how often a predicted swing was a swing. **F1** is the harmonic mean of precision and sensitivity. A probability above 0.50 counts as a swing. A probability of exactly 0.50 counts as a take.

The pooled distance model detected **84.89% of swings** and recognized **72.63% of takes**. The 2023-only distance model detected **81.29% of swings** and recognized **76.68% of takes**. Their overall accuracies differed by only 21 correct calls. The 2023-only model had the best specificity and precision among the swing models.

The downloadable table also gives average precision, balanced accuracy, observed and predicted swing rates, and all four confusion counts. Average precision summarizes precision across recall levels. Balanced accuracy averages sensitivity and specificity. [Swing metrics](swing-metrics.csv)

## What the earlier pitches contributed

The paired comparisons below use log loss. Each interval resamples the same games for both models, 1,000 times, with seed 42. A positive reduction favors the model with the added information.

| Comparison | Reduction in log loss | 95% game-bootstrap interval |
| --- | ---: | ---: |
| 2023-only distance tokens over the original swing-history MLP | 0.03067 | 0.03001 to 0.03142 |
| Add earlier paths to the pooled decisions model | 0.00210 | 0.00178 to 0.00238 |
| Add explicit distances to the pooled paths model | 0.00092 | 0.00055 to 0.00124 |
| Add the 2021 and 2022 training seasons to the distance model | 0.00035 | −0.00007 to 0.00072 |

Earlier paths helped in both years. Explicit distances slightly improved the pooled model in 2026, after slightly increasing its loss in 2025. The interval for the extra training seasons includes zero. These intervals describe variation across evaluation games for the fitted checkpoints. The token models also differ from the original MLP in architecture and access to the count and current trajectory. [Paired results](paired-comparisons.csv) · [2025 token study](../pitch-tokens/README.md)

## Contact, called strikes, and batted-ball outcomes

| Model | Pitches | Log loss ↓ | Brier ↓ | ROC AUC ↑ | Accuracy | Sensitivity | Specificity | Precision | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Contact | 361,707 | 0.4857 | 0.1565 | 0.7359 | 78.49% | 94.84% | 30.07% | 80.07% | 0.8683 |
| Called strike | 381,590 | 0.1775 | 0.0476 | 0.9867 | 93.64% | 95.06% | 92.96% | 86.60% | 0.9063 |

The study defines positive contact as a foul or a ball put in play within its selected swing events. Its negative class includes foul tips. Contact sensitivity reached 94.84%, while specificity reached only 30.07%. The called-strike model compares called strikes with balls on eligible takes.

| Regression model | Pitches | RMSE | MAE | R² |
| --- | ---: | ---: | ---: | ---: |
| Collision efficiency | 233,049 | 0.10088 | 0.07772 | 0.1239 |
| Launch angle | 233,049 | 30.06° | 24.16° | 0.1541 |

The regression sample requires observed collision efficiency below 0.3001 and a recorded target. Collision efficiency is a ratio. Launch-angle errors use degrees. [Other outcome metrics and confusion counts](other-outcomes.csv)

## Data and scoring

The December 7, 2026 Statcast snapshot contained 766,340 rows. The program retained 763,262 pitches across 2,598 games from March 15 through October 28. They include 37,636 spring-training pitches, 714,113 regular-season pitches, and 11,513 postseason pitches. The comparison excludes the first eligible pitch in each of 196,452 plate appearances so all nine swing models can score every row.

Scoring reused the fitted checkpoints and the threshold from the earlier experiments. History models can read swing decisions on earlier 2026 pitches in the same appearance. The study's existing swing definition labels one tracked `swinging_pitchout` as a take. [Outcome definitions and eligibility](../../docs/methodology.md)

Statcast moved the reported plate coordinates from the front of the plate to its middle in 2026. The strike-zone limits also changed to ABS-defined limits. Scoring used the 2026 fields as published. This measurement change matters when comparing seasons. [Statcast CSV field definitions](https://baseballsavant.mlb.com/csv-docs)

## Repeat this evaluation

Use the three saved training directories from the original and token studies. Run the commands from the repository root. The example reads the same local Statcast snapshot for each fit.

```sh
python -m saberseminar score --run-dir runs/full-study --csv runs/statcast-inputs/statcast-2026.csv.gz --output-dir results/2026/full-study
python -m saberseminar.token_study score --run-dir runs/tokens-2021-2023 --input-dir runs/statcast-inputs --year 2026 --output-dir results/2026/tokens-2021-2023
python -m saberseminar.token_study score --run-dir runs/tokens-2023 --input-dir runs/statcast-inputs --year 2026 --output-dir results/2026/tokens-2023
python scripts/evaluate_study.py results/2026/full-study/scored_pitches.csv results/2026/full-study/evaluation
python scripts/evaluate_tokens.py results/2026/tokens-2021-2023/swing.csv.gz results/2026/tokens-2023/swing.csv.gz results/2026/full-study/scored_pitches.csv results/2026/swing-comparison
```

To download data, replace the first command's CSV option with `--dates 2026-01-01 2026-12-31`. Omit `--input-dir` from the two token commands. The study's pybaseball season window covers March 15 through November 15. Updated Statcast records can change later results.

All three scoring manifests reported the same prepared-data SHA-256 hash, `a54df3a7db8c729ce4735f628408567bf76d1d45225dc2b1d200ab2ad1f0466a`. The evaluators matched the pitch keys, swing labels, and history eligibility before comparing the model scores. [Model revision](https://github.com/antmui1/saberseminar-2025/tree/b4328a04e2dbea71698863f926dcb0f394711056)
