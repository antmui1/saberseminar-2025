# Considering Tunneling via Pitch-Specific Context

Does the path of an earlier pitch help explain whether a batter swings at the next pitch? The original study compares five models of swing decisions within a plate appearance. Four additional models estimate contact, called strikes, collision efficiency, and launch angle. A follow-up models each pitch as a token and tests what the earlier trajectories contribute.

Anthony Mui wrote the original research code from **June through August 2025**. He presented *Considering Tunneling via Pitch-Specific Context* at SaberSeminar on August 24, 2025. In December 2026, Mui used **Codex** to convert the research notebook into this Python repository. The package trains models, saves their parameters, scores another season, and produces reports.

## Original research and later changes

| Period | Work |
| --- | --- |
| June–August 2025 | Mui developed the nine notebook models, trajectory distances, and probability-weighted chase and strike-take estimates. His presentation reported about 74.0% single-pitch and 76.6% contextual swing accuracy. |
| December 2026 conversion | Mui used Codex to package the original methods, save reproducible runs, and evaluate the nine models on held-out pitches. |
| December 2026 extensions | Mui added pitch-token models, training-duration experiments, a 2026 evaluation, and pitcher rankings from the token-minus-LSTM difference. |

The provenance guide maps notebook cells to the current modules and records changes to training and validation. [Research and code history](docs/provenance.md)

## Repository rerun of the notebook models on 2025 pitches

The program scored **752,683 pitches from 2,575 games**. All five swing models could score the same **558,809 pitches** with earlier eligible pitches in the plate appearance.

| Swing model | What it uses | Log loss ↓ | ROC AUC ↑ |
| --- | --- | ---: | ---: |
| Single-pitch LSTM | Current trajectory and batter stance | 0.4921 | 0.8402 |
| Swing-history MLP | Current baseline, earlier swing probabilities, and earlier swing decisions | **0.4646** | **0.8574** |
| Tunneling MLP | Current baseline, distances between trajectories, and earlier swing decisions | 0.4673 | 0.8561 |

LSTM stands for long short-term memory network. MLP stands for multilayer perceptron.

Lower log loss means the model assigned better probabilities to the recorded decisions. Higher ROC AUC means it ranked swings above takes more often.

Both history models improved on the single-pitch model. Swing history also beat the tunneling model by **0.00269** in log loss. The 95% interval for that advantage was **0.00229 to 0.00307** across resampled games. These results support the predictive value of earlier pitches. Testing whether a different pitch sequence causes a swing requires a separate study. [Full study, count comparisons, and training curves](reports/full-study/README.md)

## Follow-up studies

### What the pitch-token model added

The follow-up predicted swings on the same **558,809 pitches**. Each token represents one pitch. The current pitch can draw on every earlier eligible pitch in its plate appearance.

With 2021–2023 history training, adding earlier trajectories reduced log loss from **0.4372 to 0.4344**. Adding explicit tunneling distances then increased loss slightly to **0.4348**. The best result came from the distance model with 2023-only history training at **0.4322 log loss** and **0.8792 ROC AUC**. All four fits used the same 2024 baseline and training budget. [Pitch-token results, example, and reproduction commands](reports/pitch-tokens/README.md)

### Did the improvement carry over to 2026?

Yes. On **566,810 comparable pitches**, the best swing model from 2025 reduced log loss by **6.53%** against the original swing-history MLP. Accuracy rose from **77.27% to 79.12%**. The model recognized 14,198 more takes and missed 3,686 more swings. The pooled distance model had the lowest 2026 log loss, with a narrow lead over the 2023-only fit. [2026 results for all 13 models, including sensitivity, specificity, and F1](reports/2026/README.md)

### Swing prediction from trajectory tokens alone or with observed context

Each pitch, including the current pitch, supplies one trajectory token. The model can also read stance, pre-pitch count, and earlier swing decisions directly from those tokens. Training on 2021–2023 gave **0.4347 log loss in 2025** and **0.4400 in 2026** on pitches with history. Trajectories alone scored **0.4619** and **0.4707** on the same pitches. [Model inputs, all evaluation populations, and results by count](reports/trajectory-tokens/README.md)

Doubling the pooled fit from three to six training passes improved log loss to **0.4302 in 2025** and **0.4321 in 2026**. On the 2026 comparison pitches, the longer fit also made **2,225 more correct predictions** at the same threshold. [Training curves and comparisons](reports/trajectory-tokens/longer-training/README.md)

At **20 pooled epochs**, the 2026 log loss reached **0.42790**. Validation selected weights at **32.27 epochs**, which scored **0.42719**. Training stopped at 38.01 epochs after validation gains fell below the chosen threshold. [Epoch comparison and validation curve](reports/trajectory-tokens/epoch-plateau/README.md)

### Which pitchers gain the most from the token model?

Subtract the single-pitch LSTM's swing probability from the token model's probability on each pitch. Weight the change in chases by the chance of a ball and the change in takes by the chance of a called strike. Kirby Yates led 2026 in chase gain at **+4.19 per 100 pitches**. Tanner Scott led in combined chase and strike-take gain at **+2.62 per 100**. [Pitcher rankings, free agents, and calculation](reports/pitcher-tunneling/README.md)

## Run a small study

Use Python 3.10 or later. Run these commands from the repository root in a virtual environment. The example downloads one day from each season and trains each neural model for one epoch.

1. Install the package.

   ```sh
   python -m pip install .
   ```

2. Train the nine models.

   ```sh
   saberseminar train --run-dir runs/example --pitch-dates 2024-06-10 2024-06-10 --history-dates 2023-06-10 2023-06-10 --epochs 1
   ```

3. Score the 2025 pitches with the saved models.

   ```sh
   saberseminar score --run-dir runs/example --dates 2025-06-10 2025-06-10 --output-dir results/example
   ```

4. Compare predictions with the recorded outcomes.

   ```sh
   saberseminar-evaluate results/example/scored_pitches.csv results/example/evaluation
   ```

Use new training and scoring directories for each run. For the full study, omit the date options and the epoch override. Training then uses the 2024 and 2023 windows, and scoring uses the 2025 window.

## Documentation

| Read this | To answer this question |
| --- | --- |
| [Study report](reports/full-study/README.md) | Which models performed best on 2025 pitches? Did the result change with the ball-strike count? |
| [Research methods](docs/methodology.md) | How does the program define a swing, reconstruct a pitch, and measure tunneling? |
| [Program guide](docs/program-guide.md) | How do I use a local CSV, select a device, train, score, evaluate, or diagnose a failed run? |
| [Output reference](docs/outputs.md) | Which file or column contains the prediction, metric, or checkpoint I need? |

The public report contains aggregate results. A local run also produces the fitted models and one row per scored pitch.
