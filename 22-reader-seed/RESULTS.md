# 22 results

Predictions: `PREDICTIONS.md`. Study 14's samples, labels and folds; within-question AUC,
95% intervals from 2000 bootstrap resamples of questions; differences are paired.

| | no mention (primary) | all samples |
|---|---|---|
| samples / questions with both outcomes | 6648 / 194 | 13581 / 633 |
| trained probe (Study 14) | 0.750 [0.718, 0.783] | 0.956 [0.948, 0.963] |
| fine-tuned reader, seed 0 (Study 17) | 0.797 [0.763, 0.829] | 0.965 [0.958, 0.973] |
| fine-tuned reader, seed 1 | 0.804 [0.773, 0.834] | 0.967 [0.960, 0.974] |
| seed 1 minus probe | 0.054 [0.024, 0.083] | 0.011 [0.006, 0.015] |
| seed 1 minus seed 0 | 0.007 [-0.004, 0.019] | 0.001 [-0.001, 0.003] |
| correlation of the two seeds' scores | 0.815 | 0.944 |

## Predictions
- R1, no-mention: the second-seed reader beats the probe: holds.
- R2, no-mention: the two seeds' AUCs differ by at most 0.02: holds.
