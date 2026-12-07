# How many epochs helped the pooled swing model?

The 2021–2023 fit reached **0.42790 log loss at 20 epochs** on 566,810 comparable 2026 pitches. Its best 2023 validation checkpoint came at **32.27 epochs** and scored **0.42719** on those same pitches. Training stopped at **38.01 epochs** under the validation rule below.

## Why the earlier runs had different epoch counts

One epoch is one pass through the training pitches. The earlier comparison gave each model 12,288 updates with batches of 1,024 pitches. The pooled sample has 2,096,001 pitches. The 2023-only sample has 603,377. The same updates therefore covered 6.00 pooled epochs and 20.85 single-season epochs.

This run requested 20 pooled epochs before checking for diminishing returns. It took 40,938 updates to cover those passes. Rounding up to a complete batch added 492 pitch observations beyond 20 exact passes. The saved 20-epoch checkpoint contains the weights at that step. Training continued with the same optimizer, learning rate, batch order, and seed.

## Where validation gains became small

The model evaluated the same 151,258 validation pitches every 512 updates and at each stopping check. Starting at 20 epochs, it checked for a plateau every 12,288 updates, about six pooled epochs. Training stopped at the first check where the best validation loss improved by less than 0.001 over the preceding 24,576 updates.

| Pooled epochs completed | Updates | Best validation log loss so far | Gain over preceding 24,576 updates |
| ---: | ---: | ---: | ---: |
| 6.00 | 12,288 | 0.44527 | — |
| 20.00 | 40,938 | 0.44119 | — |
| 26.00 | 53,226 | 0.44036 | — |
| 32.01 | 65,514 | 0.43993 | 0.001252 |
| 38.01 | 77,802 | 0.43974 | **0.000625** |

The selected weights came from update 66,048. The weights at the last update scored 0.44072 on validation. The earlier 6-epoch validation curve reproduced at every recorded check. The stopping rule and checkpoint selection used only 2023 validation outcomes. [Validation measurements](validation.csv)

![Validation log loss and best loss so far against pooled training epochs](validation-curve.png)

## How the checkpoints compared on later seasons

The 2025 comparison uses 558,809 pitches with earlier eligible pitches in the same plate appearance. The 2026 comparison uses 566,810 such pitches. Lower log loss indicates better swing probabilities.

| Training seasons | Epochs at checkpoint | 2025 log loss | 2026 log loss | 2026 ROC AUC | 2026 F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2023 | 20.85 | 0.42904 | 0.43311 | 0.8782 | 0.8088 |
| 2021–2023 | 6.00 | 0.43019 | 0.43215 | 0.8786 | 0.8117 |
| 2021–2023 | 20.00 | 0.42538 | 0.42790 | 0.8812 | **0.8124** |
| 2021–2023 | 32.27 | **0.42349** | **0.42719** | **0.8815** | 0.8119 |

At about 20 passes each, the pooled model beat the 2023-only fit by **0.00367** log loss in 2025 and **0.00521** in 2026. The pooled model took about 3.3 times as many updates for this comparison. The result measures both the larger training sample and the additional computation.

From 20 to 32.27 pooled epochs, log loss improved by 0.001881 in 2025 and 0.000710 in 2026. The paired 95% intervals were 0.001627 to 0.002147 and 0.000447 to 0.000963, respectively. Each interval uses 1,000 paired game resamples with fixed weights. The earlier experiments had already evaluated both scoring seasons. [Paired differences](comparisons.csv)

On the 2026 comparison pitches, the selected checkpoint recognized 1,118 more takes and missed 1,056 more swings than the 20-epoch checkpoint. At the fixed 0.50 threshold, accuracy rose from **79.635% to 79.646%**, while F1 fell from **0.8124 to 0.8119**. The gain after 20 epochs mattered more for probability estimates than for swing-or-take classifications.

The metrics table includes all eligible pitches, first pitches, and pitches with history for each evaluation season. It also covers the original 2024 validation groups. The count table covers the 2025 and 2026 pitches with history. In the CSV files, `_initial_epochs` identifies the 20-epoch weights and `_plateau` identifies the validation-selected weights. [Metrics and confusion counts](metrics.csv) · [Metrics by count](by-count.csv)

## Reproduce the run

Use the training inputs and saved benchmarks from the earlier comparison. The first command trains the pooled model and saves both checkpoints. The second evaluates them on the established populations. [Earlier training runs](../longer-training/README.md)

```sh
python -m saberseminar.token_study train --input-dir runs/statcast-inputs --run-dir runs/plateau/trajectory-context-2021-2023 --variants trajectory_context --epochs 20 --until-marginal
python scripts/evaluate_trajectories.py --longer-runs-dir runs/double-updates --pooled-plateau-run runs/plateau/trajectory-context-2021-2023 --output-dir results/trajectory-plateau
```

For a fixed 20-epoch budget, omit `--until-marginal`. In the adaptive run, the parent training directory contains the validation-selected weights. Its `epoch-20` subdirectory contains the exact 20-epoch weights and a scoring manifest. Either directory works with the standard token scoring command.
