# 19 results

Predictions: `PREDICTIONS.md`. Studies 14 and 18 pooled (13581 and 9712 samples after 0 repeated generations were dropped, 633 questions);
within-question AUC, 95% intervals from 2000 bootstrap resamples of questions; differences are paired. Pre-registered, not blind.

| | silent (primary) | no mention | all samples |
|---|---|---|---|
| samples / questions with both outcomes | 4621 / 100 | 11471 / 243 | 23293 / 633 |
| bag of words | 0.567 [0.517, 0.625] | 0.682 [0.653, 0.713] | 0.907 [0.896, 0.917] |
| frozen language-model reader | 0.568 [0.518, 0.631] | 0.698 [0.664, 0.734] | 0.943 [0.932, 0.952] |
| trained probe | 0.630 [0.596, 0.671] | 0.774 [0.746, 0.802] | 0.962 [0.954, 0.969] |
| talk rule | 0.500 [0.500, 0.500] | 0.580 [0.562, 0.598] | 0.632 [0.623, 0.642] |
| probe minus bag of words | 0.063 [0.010, 0.115] | 0.092 [0.068, 0.116] | 0.055 [0.048, 0.062] |
| probe minus frozen reader | 0.062 [0.008, 0.106] | 0.075 [0.052, 0.099] | 0.019 [0.015, 0.024] |
| frozen reader minus bag of words | 0.001 [-0.037, 0.040] | 0.017 [-0.008, 0.040] | 0.036 [0.029, 0.043] |

Probe layers chosen per fold: [40, 50, 40, 60, 60]. Labels shuffled within question (layer 50, 10 draws): silent AUC mean 0.499 (range 0.469-0.526).

## Predictions
- P1, silent: the probe is above chance: holds.
- P2, silent: the frozen reader is above chance: holds.
- P3, silent: the probe beats the bag of words: holds.
- P4, silent: the probe beats the frozen reader: holds.
