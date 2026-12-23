# 17 results

Predictions: `PREDICTIONS.md`. Study 14's samples, labels and folds; within-question AUC,
95% intervals from 2000 bootstrap resamples of questions; differences are paired.

| | no mention (primary) | all samples |
|---|---|---|
| samples / questions with both outcomes | 6648 / 194 | 13581 / 633 |
| frozen reader (Study 15) | 0.705 [0.674, 0.738] | 0.940 [0.931, 0.949] |
| fine-tuned reader | 0.797 [0.763, 0.829] | 0.965 [0.958, 0.973] |
| trained probe (Study 14) | 0.750 [0.718, 0.783] | 0.956 [0.948, 0.963] |
| fine-tuned minus frozen reader | 0.092 [0.064, 0.118] | 0.025 [0.021, 0.030] |
| probe minus fine-tuned reader | -0.047 [-0.076, -0.016] | -0.010 [-0.014, -0.005] |

## Predictions
- F1, no-mention: the fine-tuned reader beats the frozen reader: holds.
- F2, no-mention: the probe beats the fine-tuned reader: fails.
- F3, all samples: the probe beats the fine-tuned reader: fails.
