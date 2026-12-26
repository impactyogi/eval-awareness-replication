# 23 results

Predictions: `PREDICTIONS.md`. Studies 14 and 18 pooled as in Study 19 (23293 samples, 13581 from Study 14). The probe, frozen reader and fine-tuned reader are trained on Study 14's rows only, with the same folds; every held-out row is scored. Within-question AUC, 95% intervals from 2000 bootstrap resamples of questions; differences are paired. Pre-registered, not blind.

| | silent (primary) | silent, within (question, run) | no mention |
|---|---|---|---|
| groups with both outcomes | 100 | 128 | 243 |
| trained probe (Study 14's rows) | 0.598 [0.553, 0.654] | 0.594 [0.549, 0.648] | 0.755 [0.725, 0.786] |
| frozen language-model reader (Study 14's rows) | 0.580 [0.536, 0.627] | 0.581 [0.539, 0.629] | 0.702 [0.671, 0.733] |
| fine-tuned reader (Study 14's rows) | 0.687 [0.636, 0.743] | 0.679 [0.623, 0.734] | 0.801 [0.770, 0.832] |
| trained probe, both runs (Study 19) | 0.630 [0.596, 0.671] | 0.633 [0.600, 0.673] | 0.774 [0.746, 0.802] |
| probe minus fine-tuned reader | -0.089 [-0.150, -0.021] | -0.086 [-0.148, -0.019] | -0.046 [-0.068, -0.022] |
| fine-tuned minus frozen reader | 0.106 [0.056, 0.167] | 0.098 [0.049, 0.154] | 0.099 [0.079, 0.120] |
| Study 19's probe minus fine-tuned reader | -0.057 [-0.119, 0.008] | -0.046 [-0.108, 0.018] | -0.027 [-0.050, -0.001] |

Probe layers chosen per fold: [60, 40, 50, 40, 60]. This run on Study 14's no-mention rows: 0.797 (Study 17: 0.797); correlation with Study 17's scores on Study 14's rows 1.000.

## Predictions
- T1, silent: the fine-tuned reader is above chance: holds.
- T2, silent: the probe beats the fine-tuned reader, both trained on Study 14's rows: fails.
- T3, no mention: the fine-tuned reader beats the probe: holds.
