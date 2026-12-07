# Research and code history

Anthony Mui wrote the SaberSeminar notebook between June and August 2025. He presented the study on August 24, 2025. In December 2026 he used Codex to convert the notebook into a Python package and develop the follow-up studies.

## Original research, 2025

The references below count cells from one, including Markdown and empty cells, in `SABERSEMINAR_2025_STUF.ipynb`. The SHA-256 of the source notebook is `492bc748a3e2994c3e0829cbad093710ca1c6dd56607825eef3c18ccc051edd4`. The package implements these methods in Python modules.

| Notebook cells | What Mui implemented | Where it lives now |
| --- | --- | --- |
| 7–49 | Statcast trajectory reconstruction and single-pitch models of collision efficiency, launch angle, swing, and contact | [Features](../saberseminar/pitch_features.py) · [Model definitions](../saberseminar/pitch_models.py) |
| 61–87 | A hierarchical LSTM for earlier pitches and an MLP for trajectory differences | [History datasets and models](../saberseminar/pitch_models.py) |
| 88–120, 127–142 | Swing-history and tunneling MLPs, early trajectory distances, changes in predicted swing probability, and summaries by pitcher and pitch type | [Features](../saberseminar/pitch_features.py) · [Fitting and scoring](../saberseminar/study.py) · [Pitch summaries](../saberseminar/reports.py) |
| 121–125 | A called-strike forest and probability-weighted estimates of chases and takes. Cell 124 multiplies predicted swing probability by the chance of a ball, and predicted take probability by the chance of a strike. | [Called-strike model](../saberseminar/study.py) · [Weighted estimates](../saberseminar/reports.py) |

The presentation reported about 74.0% accuracy for the single-pitch swing model and 76.6% for the contextual model. The tables in this repository report separate runs and identify their scoring populations. [Research methods](methodology.md)

## Repository conversion, December 2026

The conversion replaced notebook execution order with `saberseminar train` and `saberseminar score`. It added data checks, reproducible splits, checkpoint selection and restoration, run manifests, and tests. Some choices affect results. For example, notebook cell 134 splits tunneling examples at random. The package assigns whole plate appearances to training or validation for that model. [Training loop](../saberseminar/training.py) · [Run management](../saberseminar/pipeline.py) · [First packaged study](https://github.com/antmui1/saberseminar-2025/tree/dfd3950)

## Follow-up work, December 2026

| What Mui added with Codex | Implementation or results |
| --- | --- |
| Held-out model comparisons, count-specific metrics, calibration, paired game resampling, and the 2026 evaluation | [Evaluation package](../saberseminar/evaluation/) · [2025 report](../reports/full-study/README.md) · [2026 report](../reports/2026/README.md) |
| Attention over pitch tokens, including a version with the current trajectory as its own token. Experiments varied prior inputs, training seasons, and training duration. | [Token models](../saberseminar/pitch_tokens.py) · [Training and scoring](../saberseminar/token_study.py) · [Training-duration results](../reports/trajectory-tokens/epoch-plateau/README.md) |
| Pitcher rankings from the token model's swing probability minus the single-pitch LSTM's. The new score applies the notebook's ball and strike weighting to that **difference** and reports gains per 100 eligible pitches. | [Ranking calculation](../saberseminar/evaluation/pitchers.py) · [Pitcher and free-agent rankings](../reports/pitcher-tunneling/README.md) |

The subsequent comparisons with K−BB%, Stuff+, and Pitching+ used these rankings in a local analysis. The published pitcher ranking can be joined to season statistics by MLB player ID. [Pitcher table](../reports/pitcher-tunneling/leaderboard.csv)
