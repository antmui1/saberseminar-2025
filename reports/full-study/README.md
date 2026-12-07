# Full-season pitch tunneling study

The swing-history model had the lowest log loss on the 2025 comparison sample. It scored **0.4646**, followed by 0.4673 for the tunneling model and 0.4921 for the single-pitch model. Earlier swing decisions and pitch information helped predict the next swing. The two history models differed in how they described earlier pitches.

## Data and coverage

| Season | Role | First and last returned game | Source pitches | Eligible pitches |
| --- | --- | --- | ---: | ---: |
| 2024 | Pitch and prior-trajectory model fitting | 2024-03-15 to 2024-10-30 | 760,249 | 741,838 |
| 2023 | History models and called-strike fitting | 2023-03-15 to 2023-11-01 | 774,038 | 754,635 |
| 2025 | Held-out scoring | 2025-03-15 to 2025-11-01 | 770,795 | 752,683 |

The program scored 752,683 eligible pitches from 2,575 games. Of these, 193,874 were the first eligible pitch of an appearance. The five swing models could score all the remaining **558,809** pitches. Batters swung at 53.2% of those pitches.

| Source season | Spring training pitches | Regular season pitches | Postseason pitches |
| --- | ---: | ---: | ---: |
| 2024 | 35,482 | 711,899 | 12,868 |
| 2023 | 41,476 | 720,684 | 11,878 |
| 2025 | 44,022 | 712,528 | 14,245 |

The input files follow the season dates and game types that pybaseball 2.2.7 requests. The table gives the dates of returned games.

## Swing predictions on the same 2025 pitches

| Model | Log loss ↓ | Brier ↓ | ROC AUC ↑ | Log-loss gain vs. single pitch [95% interval] |
| --- | ---: | ---: | ---: | ---: |
| Single-pitch LSTM | 0.4921 | 0.1623 | 0.8402 | Reference |
| Hierarchical LSTM | 0.6796 | 0.2434 | 0.5831 | -0.18750 [-0.18893, -0.18607] |
| Trajectory-difference MLP | 0.5400 | 0.1805 | 0.8031 | -0.04787 [-0.04902, -0.04669] |
| Swing-history MLP | 0.4646 | 0.1528 | 0.8574 | +0.02755 [+0.02687, +0.02822] |
| Tunneling MLP | 0.4673 | 0.1535 | 0.8561 | +0.02486 [+0.02423, +0.02545] |

Lower log loss and lower Brier score indicate better probability estimates. Higher ROC AUC indicates better ranking of swings and takes. A positive gain means the model improved log loss over the reference.

The evaluation script resampled entire games 1,000 times. Each draw used the same games for every model. The 95% intervals describe variation across games with fixed model weights. They exclude uncertainty from training again. [Comparison data](swing-comparison.csv)

![Observed swing rate against predicted swing probability for five models](swing-calibration.png)

Each point represents a probability bin ten percentage points wide with at least 100 predictions. The diagonal marks perfect calibration. [Bin counts and observed rates](calibration.csv)

## Results by ball-strike count

Both history MLPs use the current baseline probability and earlier swing decisions. One uses changes in earlier baseline probabilities. The other uses distances between trajectories.

Across games, swing history beat tunneling by **0.00269** in log loss. The 95% interval for the swing-history advantage was **0.00229 to 0.00307**. [Paired comparison](tunnel-vs-history.csv)

| Ball-strike count | Pitches | Observed swing rate | Tunneling gain vs. single pitch | Tunneling gain vs. swing history |
| --- | ---: | ---: | ---: | ---: |
| 0–1 | 97,722 | 49.2% | -0.00522 | -0.00088 |
| 0–2 | 50,745 | 50.0% | +0.02315 | -0.00171 |
| 1–0 | 73,031 | 42.8% | +0.01870 | +0.00313 |
| 1–1 | 75,645 | 54.6% | +0.00110 | -0.00117 |
| 1–2 | 73,694 | 57.1% | +0.04355 | -0.00705 |
| 2–0 | 24,697 | 41.1% | +0.01382 | +0.00055 |
| 2–1 | 38,888 | 58.2% | -0.00906 | -0.00127 |
| 2–2 | 62,981 | 64.2% | +0.06997 | -0.00586 |
| 3–0 | 7,603 | 8.4% | +0.16236 | -0.05902 |
| 3–1 | 15,856 | 54.0% | -0.01360 | +0.01600 |
| 3–2 | 37,947 | 70.5% | +0.08311 | -0.00927 |

Positive gains in this table favor tunneling. At 3–0, tunneling improved log loss by 0.16236 over the single-pitch model. Swing history still beat tunneling by 0.05902 at that count. At 3–1, tunneling beat swing history, but the single-pitch model beat tunneling.

These comparisons use the recorded pitches at each count. Differences in hitters, pitch selection, and earlier sequences can contribute to a count-specific result. [All five model losses by count](swing-by-count.csv)

## Other outcomes in 2025

| Model | Eligible pitches | Log loss | Brier | ROC AUC |
| --- | ---: | ---: | ---: | ---: |
| Contact | 357,893 | 0.4846 | 0.1561 | 0.7383 |
| Called strike | 375,081 | 0.1937 | 0.0537 | 0.9817 |

| Model | Eligible pitches | RMSE | Mean absolute error | R² |
| --- | ---: | ---: | ---: | ---: |
| Collision efficiency | 234,513 | 0.1005 | 0.0784 | 0.133 |
| Launch angle | 234,511 | 29.8396° | 23.9112° | 0.161 |

Contact evaluation uses the five swing descriptions in the methods guide. The forest predicts called strikes on balls and called strikes. Both regressions require observed collision efficiency below 0.3001. Launch-angle evaluation also requires a recorded angle. [Cohort definitions](../../docs/methodology.md#outcome-definitions) · [Outcome metrics](other-outcomes.csv)

## Changes in swing probability

On the common sample, the tunneling model increased mean swing probability by **2.97 percentage points** relative to the single-pitch model. The median absolute change was **5.91 points**. The 90th percentile was **15.67 points**. These values describe model predictions for recorded pitches.

The 30-step inverse-distance measure had a Spearman correlation of **0.506** with the absolute swing-history adjustment. This calculation used 558,809 pitches. Longer appearances provide more terms in the inverse-distance sum. The tunneling MLP uses individual 36-step distances. [Distance definitions](../../docs/methodology.md#three-distance-measures)

## Training-season validation

| Neural model | Training pitches | Validation pitches | Selected epoch | Validation metric |
| --- | ---: | ---: | ---: | --- |
| Collision efficiency | 180,182 | 45,046 | 18 | RMSE 0.0979 |
| Launch angle | 180,182 | 45,046 | 40 | RMSE 30.02° |
| Single-pitch swing | 593,470 | 148,368 | 19 | ROC AUC 0.817 |
| Contact | 283,349 | 70,838 | 6 | ROC AUC 0.733 |
| Hierarchical LSTM | 413,611 | 137,478 | 8 | ROC AUC 0.584 |
| Trajectory-difference MLP | 413,611 | 137,478 | 69 | ROC AUC 0.808 |
| Swing-history MLP | 603,377 | 151,258 | 16 | ROC AUC 0.852 |
| Tunneling MLP | 603,377 | 151,258 | 20 | ROC AUC 0.851 |

The 200-tree forest classified 92.9% of its validation takes correctly. Each neural model selected its checkpoint within its training season. All 2025 comparisons used those selected weights. [Selected validation metrics](training-validation.csv)

## Would more epochs help?

| Model | Epochs run | Selected epoch | Metric | Best in first half | Best in full run |
| --- | ---: | ---: | --- | ---: | ---: |
| Collision efficiency | 20 | 18 | RMSE ↓ | 0.0980 | 0.0979 |
| Launch angle | 40 | 40 | RMSE ↓ | 30.4745 | 30.0235 |
| Single-pitch swing | 20 | 19 | Log loss ↓ | 0.5202 | 0.5157 |
| Contact | 20 | 6 | Log loss ↓ | 0.4883 | 0.4883 |
| Hierarchical LSTM | 10 | 8 | Log loss ↓ | 0.6792 | 0.6791 |
| Trajectory-difference MLP | 100 | 69 | Log loss ↓ | 0.5401 | 0.5353 |
| Swing-history MLP | 20 | 16 | ROC AUC ↑ | 0.8511 | 0.8517 |
| Tunneling MLP | 20 | 20 | ROC AUC ↑ | 0.8503 | 0.8508 |

The launch-angle model reached its lowest validation RMSE at epoch 40. Its RMSE fell from 30.47° at epoch 20 to 30.02° at epoch 40. This model warrants a longer trial on training-season validation data.

Collision efficiency improved little after epoch 10. Contact selected epoch 6 of 20. The trajectory-difference model selected epoch 69 of 100. The tunneling MLP selected its last epoch, with only a small improvement over its first-half ROC AUC.

A longer trial could test whether late improvements continue. The current results measure only the completed epoch budgets. Keep the 2025 comparison separate from the choice of epoch limits. The forest has no epoch setting. [Epoch-by-epoch metrics](training-curves.csv)

## Reproduce the full study

This run used Python 3.12.10 and PyTorch 2.6.0+cu126 on an NVIDIA RTX 2000 Ada Generation Laptop GPU. The receipt records the source commit, package versions, row counts, and prepared-data hashes. [Run receipt](run-receipt.json)

1. Train with the default epoch limits.

   ```sh
   saberseminar train --run-dir runs/full-study --device cuda
   ```

2. Score the 2025 season.

   ```sh
   saberseminar score --run-dir runs/full-study --output-dir results/full-study --device cuda
   ```

3. Evaluate the scored pitches.

   ```sh
   python scripts/evaluate_study.py results/full-study/scored_pitches.csv results/full-study/evaluation
   ```

For the original local snapshot, use the two training CSV options and the scoring CSV option. The files are `statcast-2024.csv.gz`, `statcast-2023.csv.gz`, and `statcast-2025.csv.gz` under `runs/statcast-inputs/`. Use fresh training and scoring destinations. Later downloads can contain source revisions. [Command options](../../docs/program-guide.md)
