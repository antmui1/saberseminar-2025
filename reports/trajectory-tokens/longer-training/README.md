# Did more training improve swing predictions?

Yes. Doubling the training budget lowered log loss in both 2025 and 2026 for both training samples. The larger fits also had the lowest matched-pitch log loss among the swing models evaluated so far. The 2023-only fit led in 2025. The pooled fit led in 2026.

Each fit uses the current pitch's trajectory token, stance, and pre-pitch count. Earlier tokens also carry the observed swing or take. This experiment varied only the number of training updates. It used the same input snapshots, batch order, seed, optimizer, and checkpoint rule as the original fits. Both extended runs reproduced all 12 original validation measurements exactly.

## Training budget

A subsequent pooled run started its stopping checks at 20 epochs and continued to 38.01 epochs. Validation selected the checkpoint at 32.27 epochs. [20-epoch comparison and stopping rule](../epoch-plateau/README.md)

An epoch is one pass through the training sample. Each optimizer update used 1,024 pitches. The same number of updates therefore covers more epochs in the smaller sample.

| Training seasons | Training pitches | Passes at 6,144 updates | Passes at 12,288 updates | Selected update, original → extended | Best 2023 validation log loss, original → extended |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2021–2023 | 2,096,001 | 3.00 | 6.00 | 6,144 → 12,288 | 0.44939 → 0.44527 |
| 2023 | 603,377 | 10.43 | 20.85 | 4,608 → 12,288 | 0.45067 → 0.44557 |

Training evaluated loss on the same 151,258 validation pitches every 512 updates. Both extended fits selected the final checkpoint. The curves fluctuate between checks. The experiment establishes an improvement at the tested budget and leaves the optimal budget open. [Validation curves](validation.csv)

## Results on matching pitches

| Evaluation | Training | Pitches | Log loss, original → extended | Relative reduction | 95% interval for absolute reduction |
| --- | --- | ---: | ---: | ---: | ---: |
| 2025 | 2021–2023 | 558,809 | 0.43472 → 0.43019 | 1.04% | 0.00414 to 0.00491 |
| 2025 | 2023 | 558,809 | 0.43493 → 0.42904 | 1.35% | 0.00555 to 0.00623 |
| 2026 | 2021–2023 | 566,810 | 0.44001 → 0.43215 | 1.79% | 0.00749 to 0.00825 |
| 2026 | 2023 | 566,810 | 0.43920 → 0.43311 | 1.39% | 0.00574 to 0.00646 |

Each pitch in this comparison has eligible history in its plate appearance. The paired intervals resample games 1,000 times with fixed weights and seed 42. Both scoring seasons had appeared in earlier reports. Checkpoint selection used only the 2023 validation split. [Paired comparisons](comparisons.csv)

In 2026, the extended pooled fit also beat the earlier pooled distance model, which used baseline swing probabilities and explicit tunneling distances. Log loss fell from 0.43850 to 0.43215. This comparison uses different training budgets and feature sets. Isolating the effect of the distance input would require matching both budgets and other inputs.

## What changed at the 0.50 threshold?

| Metric | Pooled fit, 6,144 updates | Pooled fit, 12,288 updates |
| --- | ---: | ---: |
| ROC AUC | 0.8743 | 0.8786 |
| Brier score | 0.14376 | 0.14097 |
| Accuracy | 79.06% | 79.45% |
| Sensitivity | 84.08% | 83.57% |
| Specificity | 73.38% | 74.80% |
| Precision | 78.10% | 78.92% |
| F1 | 0.8098 | 0.8117 |

On these 2026 pitches, the extended model recognized 3,777 more takes and missed 1,552 more swings. That produced 2,225 more correct predictions. The metrics file includes the 2023 validation sample, the 2024 evaluation populations, and all, first, and later eligible pitches in both scoring seasons. [Metrics for both budgets](metrics.csv) · [Metrics by count](by-count.csv)

## Repeat the comparison

Start with the original fits and the same Statcast snapshots. Run these commands from the repository root. [Original training instructions](../README.md#reproduce-the-runs)

```sh
python -m saberseminar.token_study train --input-dir runs/statcast-inputs --run-dir runs/double-updates/trajectory-context-2021-2023 --variants trajectory_context --updates 12288
python -m saberseminar.token_study train --input-dir runs/statcast-inputs --run-dir runs/double-updates/trajectory-context-2023 --variants trajectory_context --updates 12288 --earlier-years
python scripts/evaluate_trajectories.py --longer-runs-dir runs/double-updates --output-dir results/trajectory-double-updates
```

The evaluator saves season-level pitch predictions, metrics, comparisons, and a receipt with checkpoint and input hashes. In the comparison table, `log_loss_gain` equals reference loss minus candidate loss. The `_longer` suffix identifies the extended checkpoint.
