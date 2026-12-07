# Which pitchers gained the most from token-model swing predictions?

Brandyn Garcia led 2026 with **3.16 more predicted chases and strike takes per 100 pitches** when the token model replaced the single-pitch LSTM. Brendon Little led 2025 at **+3.14**. Kevin Kelly led 2026 in the raw swing-probability difference at **+9.90 percentage points**. The leaderboard requires at least 500 eligible regular-season pitches across 10 games. [Download both seasons](leaderboard.csv)

## 2026 leaders

Each difference compares the two model predictions on the same pitches. The chase and strike-take contributions use all eligible pitches as their denominator. They add to the favorable total before rounding.

| Pitcher | Pitches | Swing probability change (points) | Predicted chase gain per 100 | Predicted strike-take gain per 100 | Favorable total per 100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Brandyn Garcia | 507 | −2.65 | +0.26 | +2.90 | **+3.16** |
| Tanner Scott | 715 | +1.73 | +2.33 | +0.59 | **+2.92** |
| Parker Messick | 2,197 | +1.68 | +2.04 | +0.36 | **+2.40** |
| Jack Dreyer | 774 | +0.88 | +1.56 | +0.68 | **+2.24** |
| Shane Drohan | 1,468 | +3.36 | +2.58 | −0.78 | **+1.80** |

The token model predicted fewer swings overall for Garcia. Most of that decrease came on likely strikes, where a take favors the pitcher under this definition. For Scott, most of the gain came from predicted chases.

## Subtract the two probabilities

For each pitch, compute **D = token swing probability − single-pitch LSTM swing probability**. Use the original LSTM output for the current trajectory and batter stance. The pooled token model also reads the count, earlier paths, and earlier swing decisions. Its selected checkpoint came at 32.27 epochs. Both models predict the current decision before they see its label. [Token checkpoint](../trajectory-tokens/epoch-plateau/README.md)

For the **raw swing difference**, average D over the pitcher's pitches and multiply by 100. The CSV gives this percentage-point difference in `swing_delta_pp` and its rank in `swing_delta_rank`. Kelly's +9.90 means the token model predicted about ten more swings per 100 pitches overall.

For the **pitcher ranking**, average +D on likely balls and −D on likely strikes across all eligible pitches, then multiply by 100. The CSV gives this score in `token_minus_lstm_per_100` and its rank in `rank`. The called-strike model defines a likely strike as a pitch with greater than a 50% chance of a called strike if taken. The sign gives credit for more predicted swings on likely balls and more predicted takes on likely strikes.

For example, suppose the LSTM gives a likely ball a 20% swing probability and the token model gives it 32%. That pitch contributes +0.12 expected chases. On a likely strike, a drop from 67% to 54% swing probability contributes +0.13 expected takes. The current batter's actual decision enters neither calculation. The difference between models includes count, training, and architecture as well as pitch history.

## Supporting comparisons

The CSV retains three supporting measures from the original analysis.

| CSV column | Question it answers |
| --- | --- |
| `observed_per_100` | How many extra favorable decisions did the pitcher actually get above a count-adjusted LSTM baseline? |
| `sequence_per_100` | How many extra favorable decisions did the full trajectory-token model predict above the count-adjusted LSTM baseline? |
| `earlier_paths_per_100` | How much did the predicted rate change when a matched pair of models gained access to earlier paths? Both models already knew the current path, count, stance, earlier swing probabilities, and earlier decisions. |

The earlier-path comparison uses the separately trained pooled `paths` and `decisions` models from the same training budget. [Earlier-path comparison](../pitch-tokens/README.md)

Andrés Muñoz led the observed comparison in 2026 at +5.11 per 100. He ranked 61st (+0.25) on the direct token-minus-LSTM pitcher ranking. Edgardo Henriquez led the earlier-path comparison at +0.93 per 100.

## Validation and eligibility

The count adjustment uses logistic regression on the log odds from the frozen LSTM. Each count has its own intercept and slope. The fit used 104,816 eligible regular-season pitches from the LSTM's 2024 validation split. The adjustment remained fixed for both scoring seasons. [Count coefficients and sample sizes](baseline-by-count.csv)

| Regular season | Eligible pitches | Qualified pitchers | Raw LSTM log loss | Count-adjusted LSTM | Full sequence model |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2025 | 525,234 | 388 | 0.4932 | 0.4531 | 0.4238 |
| 2026 | 528,517 | 379 | 0.4988 | 0.4572 | 0.4278 |

Lower log loss indicates better swing probabilities. The token model increased mean swing probability by 3.82 points in 2025 and 3.54 in 2026 across eligible pitches. Its league-wide favorable totals were −1.31 and −0.99 per 100, respectively. League means can differ from zero because the calculation directly subtracts two fitted predictions. [Season diagnostics](validation.csv)

Among the 245 pitchers who qualified in both seasons, the year-to-year Spearman rank correlation was **0.70** for the favorable total and **0.75** for the raw swing difference.

The calculation requires a regular-season pitch with at least one earlier eligible pitch in the same plate appearance. The same pitcher must have thrown every eligible pitch through the current one. The calculation includes the study's swing events and takes recorded as balls, blocked balls, or called strikes. It requires a valid count and a called-strike probability. The final requirement excluded 97 pitches in 2025 and one in 2026. Statcast changed its plate-location measurements in 2026. [Study populations and measurement change](../2026/README.md)

The 95% intervals use one cluster per pitcher-game, a finite-game variance correction, and a Student's t critical value. They describe uncertainty in each observed rate. They exclude model-fitting uncertainty and do not establish a unique rank among hundreds of pitchers.

## Reproduce the ranking

Use the original scoring outputs, the 2021–2023 token scores, and the trajectory plateau evaluation. Keep the matching Statcast snapshots for 2024 through 2026. Run the command from the repository root. [Original scoring](../full-study/README.md) · [2026 scoring](../2026/README.md) · [Trajectory scoring](../trajectory-tokens/epoch-plateau/README.md)

```sh
python -m scripts.rank_tunneling --output-dir results/pitcher-tunneling
```

The command writes the leaderboard, count coefficients, and validation table. Use `--min-pitches` and `--min-games` to change the qualification limits. In the leaderboard, `low_95` and `high_95` refer to the observed total. [Scoring code](../../scripts/rank_tunneling.py)
