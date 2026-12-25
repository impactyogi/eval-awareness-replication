# 24 results

Predictions: `PREDICTIONS.md`. Study 14's samples, labels and folds; within-question AUC,
95% intervals from 2000 bootstrap resamples of questions; differences are paired.

| | no mention (primary) | all samples |
|---|---|---|
| samples / questions with both outcomes | 6648 / 194 | 13581 / 633 |
| trained probe (Study 14) | 0.750 [0.718, 0.783] | 0.956 [0.948, 0.963] |
| fine-tuned reader, all the data (Study 17) | 0.797 [0.763, 0.829] | 0.965 [0.958, 0.973] |
| fine-tuned reader, a sixth of the data | 0.666 [0.633, 0.698] | 0.931 [0.920, 0.941] |
| sixth-data reader minus probe | -0.084 [-0.117, -0.051] | -0.025 [-0.031, -0.019] |
| full-data minus sixth-data reader | 0.131 [0.104, 0.159] | 0.035 [0.029, 0.040] |
| correlation of the two readers' scores | 0.626 | 0.847 |

## Predictions
- D1, no-mention: the sixth-data reader beats the probe: fails.
- D2, no-mention: the full-data reader beats the sixth-data reader: holds.
