# Which pitchers gained the most from token-model swing predictions?

Tanner Scott led 2026 with **2.62 more predicted chases and strike takes per 100 pitches**, weighted by the probability of each call. Brendon Little led 2025 at **+3.08**. Kevin Kelly led 2026 in the raw swing-probability difference at **+9.90 percentage points**. The leaderboard requires at least 500 eligible regular-season pitches across 10 games. [Download both seasons](leaderboard.csv)

## 2026 leaders

Each difference compares the two model predictions on the same pitches. The chase and strike-take contributions use all eligible pitches as their denominator. They add to the favorable total before rounding.

| Pitcher | Pitches | Swing probability change (points) | Predicted chase gain per 100 | Predicted strike-take gain per 100 | Favorable total per 100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tanner Scott | 715 | +1.73 | +2.18 | +0.44 | **+2.62** |
| Brandyn Garcia | 507 | −2.65 | −0.18 | +2.47 | **+2.29** |
| Parker Messick | 2,197 | +1.68 | +1.92 | +0.24 | **+2.15** |
| Jack Dreyer | 774 | +0.88 | +1.39 | +0.50 | **+1.89** |
| José Alvarado | 851 | +4.65 | +3.25 | −1.40 | **+1.85** |

Scott gained most from predicted chases. Garcia gained from predicted strike takes. On chases alone, Kirby Yates led all 379 pitchers at **+4.19 per 100**. [2026 chase rankings](chase-rankings-2026.csv)

Paul Sewald led the 47 qualified unsigned free agents on December 7, 2026, at **+3.41 weighted chases per 100**. Alvarado ranked second at **+3.25** and led that group in combined gain. The dated table ranks the unsigned pitchers by the same chase score and includes their league-wide ranks. [Free-agent rankings](unsigned-free-agents-2026-12-07.csv) · [MLB free-agent tracker](https://www.mlb.com/news/mlb-free-agents-2026-2027)

## Subtract the two probabilities

For each pitch, compute **D = token swing probability − single-pitch LSTM swing probability**. Use the original LSTM output for the current trajectory and batter stance. The pooled token model also reads the count, earlier paths, and earlier swing decisions. Its selected checkpoint came at 32.27 epochs. Both models predict the current decision before they see its label. [Token checkpoint](../trajectory-tokens/epoch-plateau/README.md)

For the **raw swing difference**, average D over the pitcher's pitches and multiply by 100. The CSV gives this percentage-point difference in `swing_delta_pp` and its rank in `swing_delta_rank`. Kelly's +9.90 means the token model predicted about ten more swings per 100 pitches overall.

Let **S** be the called-strike model's probability of a strike if the batter takes. The probability of a ball if taken is **1 − S**. Use both probabilities on every pitch.

| Measure | Contribution from one pitch | Rank column |
| --- | --- | --- |
| Predicted chase gain | (1 − S) × D | `chase_rank` |
| Predicted strike-take gain | −S × D | |
| Combined gain | (1 − 2S) × D | `rank` |

Average each contribution over all eligible pitches and multiply by 100. The combined score appears in `token_minus_lstm_per_100`. The columns `expected_strikes` and `expected_balls` sum the strike and ball probabilities over those same pitches.

For example, suppose the LSTM predicts a 20% chance of a swing and the token model predicts 30%. On a pitch with an 80% chance of a ball, that change adds 0.08 expected chases and subtracts 0.02 expected strike takes. The net gain is 0.06. On a 50/50 pitch, the two contributions cancel in the combined score. The difference between models includes count, training, and architecture as well as pitch history.

## Supporting comparisons

The three supporting measures use the same probability weights. The observed measure credits an actual swing with the probability of a ball and a take with the probability of a strike. Its favorable-decision total can therefore be fractional.

| CSV column | Question it answers |
| --- | --- |
| `observed_per_100` | How many extra favorable decisions did the pitcher actually get above a count-adjusted LSTM baseline? |
| `sequence_per_100` | How many extra favorable decisions did the full trajectory-token model predict above the count-adjusted LSTM baseline? |
| `earlier_paths_per_100` | How much did the predicted rate change when a matched pair of models gained access to earlier paths? Both models already knew the current path, count, stance, earlier swing probabilities, and earlier decisions. |

The earlier-path comparison uses the separately trained pooled `paths` and `decisions` models from the same training budget. [Earlier-path comparison](../pitch-tokens/README.md)

Andrés Muñoz led the weighted observed comparison in 2026 at +4.60 per 100. He ranked 58th (+0.56) on the direct token-minus-LSTM pitcher ranking and led the earlier-path comparison at +0.90.

## Validation and eligibility

The count adjustment uses logistic regression on the log odds from the frozen LSTM. Each count has its own intercept and slope. The fit used 104,816 eligible regular-season pitches from the LSTM's 2024 validation split. The adjustment remained fixed for both scoring seasons. [Count coefficients and sample sizes](baseline-by-count.csv)

| Regular season | Eligible pitches | Qualified pitchers | Raw LSTM log loss | Count-adjusted LSTM | Full sequence model |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2025 | 525,234 | 388 | 0.4932 | 0.4531 | 0.4238 |
| 2026 | 528,517 | 379 | 0.4988 | 0.4572 | 0.4278 |

Lower log loss indicates better swing probabilities. The token model increased mean swing probability by 3.82 points in 2025 and 3.54 in 2026 across eligible pitches. Its league-wide weighted favorable totals were −0.76 and −0.48 per 100, respectively. League means can differ from zero because the calculation directly subtracts two fitted predictions. [Season diagnostics](validation.csv)

Among the 245 pitchers who qualified in both seasons, the year-to-year Spearman rank correlation was **0.70** for the favorable total and **0.75** for the raw swing difference.

The calculation requires a regular-season pitch with at least one earlier eligible pitch in the same plate appearance. The same pitcher must have thrown every eligible pitch through the current one. The calculation includes the study's swing events and takes recorded as balls, blocked balls, or called strikes. It requires a valid count and a called-strike probability. The final requirement excluded 97 pitches in 2025 and one in 2026. Statcast changed its plate-location measurements in 2026. [Study populations and measurement change](../2026/README.md)

The 95% intervals use one cluster per pitcher-game, a finite-game variance correction, and a Student's t critical value. They describe uncertainty in each observed rate. They exclude model-fitting uncertainty and do not establish a unique rank among hundreds of pitchers.

## Reproduce the ranking

Use the original scoring outputs, the 2021–2023 token scores, and the trajectory plateau evaluation. Keep the matching Statcast snapshots for 2024 through 2026. Run the command from the repository root. [Original scoring](../full-study/README.md) · [2026 scoring](../2026/README.md) · [Trajectory scoring](../trajectory-tokens/epoch-plateau/README.md)

```sh
saberseminar-rank-pitchers --output-dir results/pitcher-tunneling
```

The command writes the leaderboard, count coefficients, and validation table. Use `--min-pitches` and `--min-games` to change the qualification limits. In the leaderboard, `low_95` and `high_95` refer to the observed total. [Scoring code](../../saberseminar/evaluation/pitchers.py)
