# Which pitchers drew more chases and strike takes than expected?

Andrés Muñoz led the 2026 regular season with **5.11 extra favorable decisions per 100 pitches**. He drew 251 favorable decisions on 713 eligible pitches. The current-pitch baseline expected 214.6. Edwin Díaz led 2025 at **+4.99**. The leaderboard requires at least 500 eligible pitches across 10 games in one season. [Download both seasons](leaderboard.csv)

## 2026 leaders

Each column uses all eligible pitches as its denominator. The chase and strike-take columns add to the observed total before rounding.

| Pitcher | Pitches | Extra chases per 100 | Extra strike takes per 100 | Observed total per 100 | 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| Andrés Muñoz | 713 | +3.23 | +1.87 | **+5.11** | +1.83 to +8.38 |
| Erik Sabrowski | 620 | +1.16 | +3.89 | **+5.05** | +1.91 to +8.19 |
| Mason Miller | 875 | +0.69 | +4.26 | **+4.96** | +2.56 to +7.36 |
| Brandyn Garcia | 507 | +0.30 | +4.15 | **+4.45** | +0.66 to +8.24 |
| Juan Morillo | 774 | +1.73 | +2.57 | **+4.30** | +1.58 to +7.02 |

Muñoz gained more from chases. Miller gained most of his advantage from hitters taking likely strikes. The leaders' intervals overlap. Each interval describes one pitcher's observed rate across games with the fitted models held fixed.

## How a pitch earns credit

The 2024 swing LSTM estimates swing probability from the current pitch trajectory and batter stance. A separate adjustment for each pre-pitch count gives the baseline probability, **B**. The baseline uses the same information for every pitcher and has no access to earlier pitches or the current decision.

The study's 2023 called-strike model estimates the chance of a called strike if the batter takes. A probability above 50% defines a **likely strike**. All other scored pitches are **likely balls**. A swing on a likely ball counts as a chase. A take on a likely strike counts as a strike take, even if the umpire called a ball. This rule measures swing decisions. It gives a chase the same credit whether the batter misses or hits a home run.

| Pitch class | Actual swing | Actual take |
| --- | ---: | ---: |
| Likely ball | 1 − B | −B |
| Likely strike | B − 1 | B |

For example, a chase on a likely ball with a 20% baseline swing probability earns +0.80. Taking that pitch earns −0.20. A take on a likely strike with an 80% swing probability also earns +0.80. Average the credits and multiply by 100. Zero means the pitcher got as many favorable decisions as the baseline expected for those pitches.

## How much did earlier paths explain?

The leaderboard gives three ways to read a pitcher's results. Each uses the same pitches and the same sign for pitcher benefit.

| CSV column | Question it answers |
| --- | --- |
| `observed_per_100` | How many extra favorable decisions did the pitcher actually get above the current-pitch baseline? This column sets the published rank. |
| `sequence_per_100` | How many extra favorable decisions did the full trajectory-token model predict above that baseline? The model reads count, stance, current and earlier paths, and earlier decisions. |
| `earlier_paths_per_100` | How much did the predicted rate change when a matched pair of models gained access to earlier paths? Both models already knew the current path, count, stance, earlier swing probabilities, and earlier decisions. |

For the two model comparisons, subtract the reference swing probability from the comparison probability on likely balls. Reverse the subtraction on likely strikes. The full sequence comparison uses the pooled model selected at 32.27 epochs. The earlier-path comparison uses the separately trained pooled `paths` and `decisions` models from the same training budget. [Full sequence model](../trajectory-tokens/epoch-plateau/README.md) · [Earlier-path comparison](../pitch-tokens/README.md)

**Edgardo Henriquez led the earlier-path comparison in 2026** at +0.93 favorable decisions per 100. Muñoz ranked second (+0.89), and Jared Jones ranked third (+0.85). Sabrowski ranked second in observed decisions, but adding earlier paths changed his predicted rate by −0.21 per 100. The observed score can also reflect opponent tendencies, differences the baseline misses, and sampling variation. Neither model comparison establishes the effect of changing a pitch sequence.

## Validation and eligibility

The count adjustment uses logistic regression on the log odds from the frozen LSTM. Each count has its own intercept and slope. The fit used 104,816 eligible regular-season pitches from the LSTM's 2024 validation split. The adjustment remained fixed for both scoring seasons. [Count coefficients and sample sizes](baseline-by-count.csv)

| Regular season | Eligible pitches | Qualified pitchers | Raw LSTM log loss | Count-adjusted LSTM | Full sequence model |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2025 | 525,234 | 388 | 0.4932 | 0.4531 | 0.4238 |
| 2026 | 528,517 | 379 | 0.4988 | 0.4572 | 0.4278 |

Lower log loss indicates better swing probabilities. Across all eligible pitches, observed decisions averaged −1.57 per 100 against the baseline in 2025 and −0.89 in 2026. The score uses the baseline directly, so the league mean can differ from zero. [Season diagnostics](validation.csv)

Among the 245 pitchers who qualified in both seasons, the year-to-year Spearman rank correlation was **0.50** for observed decisions and **0.64** for the earlier-path comparison. Within 2026, the correlation between those two measures was **0.25**. They identify different aspects of pitcher performance.

The calculation requires a regular-season pitch with at least one earlier eligible pitch in the same plate appearance. The same pitcher must have thrown every eligible pitch through the current one. The calculation includes the study's swing events and takes recorded as balls, blocked balls, or called strikes. It requires a valid count and a called-strike probability. The final requirement excluded 97 pitches in 2025 and one in 2026. Statcast changed its plate-location measurements in 2026. [Study populations and measurement change](../2026/README.md)

The 95% intervals use one cluster per pitcher-game, a finite-game variance correction, and a Student's t critical value. They describe uncertainty in each observed rate. They exclude model-fitting uncertainty and do not establish a unique rank among hundreds of pitchers.

## Reproduce the ranking

Use the original scoring outputs, the 2021–2023 token scores, and the trajectory plateau evaluation. Keep the matching Statcast snapshots for 2024 through 2026. Run the command from the repository root. [Original scoring](../full-study/README.md) · [2026 scoring](../2026/README.md) · [Trajectory scoring](../trajectory-tokens/epoch-plateau/README.md)

```sh
python -m scripts.rank_tunneling --output-dir results/pitcher-tunneling
```

The command writes the leaderboard, count coefficients, and validation table. Use `--min-pitches` and `--min-games` to change the qualification limits. In the leaderboard, `low_95` and `high_95` refer to the observed total. [Scoring code](../../scripts/rank_tunneling.py)
