# Does a pitch history help predict a swing?

One token represents one eligible pitch. For pitch four, the model reads the current pitch and the three earlier pitches in the same plate appearance. It knows the three earlier swing decisions. It estimates the probability of a swing on pitch four. Each new plate appearance starts a new history.

For example, on March 18, 2025, a batter swung at two splitters and took a third. At 1–2, the pitcher threw a four-seam fastball. Given its tracked path and the three earlier pitches, the pooled paths model estimated a **98.6%** swing probability. The batter put the fastball in play. This example uses game 778563, plate appearance 7. Pitch names help describe the sequence here. The model uses measured paths.

## Results on 2025 pitches

All four fits scored 752,683 eligible pitches. The comparison uses the 558,809 pitches with at least one earlier eligible pitch, across 2,575 games. The original study used the same comparison group. Lower log loss and Brier scores indicate better probabilities. Higher ROC AUC indicates better ranking.

| Model | Seasons for history training | Log loss | Brier score | ROC AUC |
| --- | --- | ---: | ---: | ---: |
| Original swing-history MLP | 2023 | 0.46459 | 0.15281 | 0.85735 |
| Tokens with earlier decisions and baseline probabilities | 2021–2023 | 0.43716 | 0.14254 | 0.87583 |
| Tokens with earlier paths added | 2021–2023 | 0.43437 | 0.14158 | 0.87782 |
| Tokens with distances added to paths | 2021–2023 | 0.43476 | 0.14179 | 0.87776 |
| Tokens with paths and distances | 2023 | **0.43223** | **0.14079** | **0.87920** |

- **Earlier paths helped.** Adding them reduced log loss by 0.00279. The 95% interval for the reduction was 0.00250 to 0.00306.
- **Explicit distances added little once the model had the paths.** Adding distances increased log loss by 0.00038. The 95% interval for the increase was 0.00005 to 0.00072.
- **Extra seasons did not improve the distance model in this run.** Adding 2021 and 2022 increased log loss by 0.00253. The 95% interval for the increase was 0.00217 to 0.00293.

Each interval uses 1,000 paired resamples of games with seed 42. The intervals describe variation among the 2025 games. All fits used one training seed. The 2023-only comparison tests the effect of adding seasons for the distance model. It does not isolate the effect of distance within 2023.

The original study already examined 2025. This follow-up uses that season again for retrospective evaluation. The token models also receive the count and the current path directly. Their advantage over the original MLP can reflect several changes. These comparisons measure prediction accuracy. A causal claim about changing the pitch sequence requires a different study. [Metrics](metrics.csv) · [Paired differences](comparisons.csv)

## What the model reads

| Input | Definition |
| --- | --- |
| Current pitch | All variants receive the full tracked path, baseline swing probability, batter stance, and pre-pitch count. |
| Earlier pitches | All variants receive each earlier baseline probability, observed swing or take, batter stance, pre-pitch count, and position in the sequence. |
| Paths | The paths and distance variants also receive the tracked path of each earlier pitch. |
| Distance | The distance variant compares the current path with each earlier path across the first 36 trajectory samples. |
| Target | The study's swing label for the current pitch. The model cannot read the current outcome or any later pitch. |

The frozen 2024 single-pitch LSTM supplies every baseline probability. A path contains 60 spatial samples of horizontal position, height, and velocity toward the plate. The token averages each channel over ten consecutive windows of six samples. It centers these channels at 0, 4, and −125, then scales them by 3, 3, and 20, respectively.

The distance calculation uses the original samples. It integrates horizontal and vertical separation with the trapezoid rule, then applies `log1p(distance) / 4`. The model scales balls by 3 and strikes by 2. Missing counts receive −1. Each token includes the logarithm of one plus its pitch lag. A flag marks the current pitch.

A neural network maps each token to 32 values. The current pitch queries the sequence with four attention heads. Each head can give different weights to earlier pitches. A residual connection, layer normalization, and a feed-forward layer produce one swing probability. The model masks padding and accepts every eligible earlier pitch, including histories longer than 15 pitches. On the first eligible pitch, it reads only the current token.

The current path uses tracking through the plate region. The probability describes a recorded pitch. A prediction before release would require different inputs. [Trajectory and swing definitions](../../docs/methodology.md) · [Token model](../../saberseminar/pitch_tokens.py)

## How the models trained

| Season | Eligible pitches | Use |
| --- | ---: | --- |
| 2021 | 743,819 | Additional training pitches |
| 2022 | 748,805 | Additional training pitches |
| 2023 | 754,635 | 603,377 training pitches and 151,258 validation pitches |
| 2024 | 741,838 | Original training and validation population for the frozen baseline |
| 2025 | 752,683 | Evaluation |

The split reserves 20% of 2023 plate appearances for validation. All four fits use the same 38,718 validation appearances. The pooled fits train on **2,096,001** pitches. Each fit starts from the same random seed and receives 6,144 AdamW updates with 1,024 pitches per update. The learning rate is 0.001 and weight decay is 0.0001.

Training reshuffles pitches after each complete pass. The fixed budget gives the pooled fits about three passes and the 2023-only fit about ten. Every 512 updates, the program measures validation log loss. It retains the checkpoint with the lowest loss. The decisions and paths fits selected update 5,632. Both distance fits selected update 6,144. [Validation curves](validation.csv) · [Training code](../../saberseminar/token_study.py)

## Reproduce the comparison

Install the package from the repository root. Complete the original full-study training and scoring runs first. Those runs supply the baseline checkpoint and the 2025 benchmark scores. Select new output directories for each command. [Original study commands](../full-study/README.md#reproduce-the-full-study)

1. Train the three pooled variants.

   ```sh
   python -m saberseminar.token_study train --baseline-run runs/full-study --run-dir runs/tokens-2021-2023
   ```

2. Train the distance variant using only the 2023 history sample.

   ```sh
   python -m saberseminar.token_study train --baseline-run runs/full-study --run-dir runs/tokens-2023 --variants distance --earlier-years
   ```

3. Score 2025 with each training run.

   ```sh
   python -m saberseminar.token_study score --run-dir runs/tokens-2021-2023 --output-dir results/tokens-2021-2023
   python -m saberseminar.token_study score --run-dir runs/tokens-2023 --output-dir results/tokens-2023
   ```

4. Compare the predictions.

   ```sh
   python scripts/evaluate_tokens.py results/tokens-2021-2023/swing.csv.gz results/tokens-2023/swing.csv.gz results/full-study/scored_pitches.csv results/token-comparison
   ```

By default, training and scoring download Statcast data. For local data, append `--input-dir runs/statcast-inputs` to each token training or scoring command. The directory must contain `statcast-YEAR.csv.gz` for each requested season. The published runs used local snapshots. Statcast can revise past records.

Use `--validation-year` to select the split season. Use `--earlier-years` to supply complete earlier seasons. An empty list selects only the split season. Use `--variants` to select inputs. Use `--updates` or `--batch-size` to change the training budget. Use `--year` to select the scoring season. Both commands accept `--device cpu` or `--device cuda`. The default uses CUDA when available.

Each training directory contains a copy of the baseline, one checkpoint per variant, validation losses, and a JSON manifest. The manifest records the input hashes, split, seed, budget, selected updates, and baseline source. Each scoring directory contains `scoring.json` and `swing.csv.gz`. The CSV contains the three pitch keys, earlier pitch count, observed swing, and one probability per fitted variant.

The evaluation script checks pitch keys, outcomes, and history eligibility across all three inputs. It writes model metrics and paired differences. A positive `log_loss_gain` means the candidate had lower loss than its reference. [Evaluation code](../../scripts/evaluate_tokens.py)
