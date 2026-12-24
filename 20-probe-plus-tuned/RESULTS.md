# 20 results

Predictions: `PREDICTIONS.md`. Study 14's samples, labels and folds; within-question AUC,
95% intervals from 2000 bootstrap resamples of questions; differences are paired.

| | no mention (primary) | all samples |
|---|---|---|
| samples / questions with both outcomes | 6648 / 194 | 13581 / 633 |
| trained probe (Study 14) | 0.750 [0.718, 0.783] | 0.956 [0.948, 0.963] |
| fine-tuned reader (Study 17) | 0.797 [0.763, 0.829] | 0.965 [0.958, 0.973] |
| probe plus fine-tuned reader | 0.799 [0.769, 0.830] | 0.967 [0.960, 0.973] |
| combined minus fine-tuned reader | 0.002 [-0.018, 0.023] | 0.001 [-0.001, 0.004] |
| combined minus probe | 0.049 [0.035, 0.064] | 0.011 [0.008, 0.014] |

## Predictions
- C1, no-mention: probe plus fine-tuned reader beats the fine-tuned reader: fails.
- C2, all samples: probe plus fine-tuned reader beats the fine-tuned reader: fails.
