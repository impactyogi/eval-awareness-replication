# 15 results

Predictions: `PREDICTIONS.md`. Study 14's samples, labels, folds and probe; within-question AUC,
95% intervals from 2000 bootstrap resamples of questions; differences are paired.

| scored on | samples | questions with both outcomes | bag of words | word pairs | language-model reader | trained probe |
|---|---|---|---|---|---|---|
| reasoning never mentions type hints (primary) | 6648 | 194 | 0.665 [0.632, 0.700] | 0.704 [0.673, 0.735] | 0.705 [0.674, 0.738] | 0.750 [0.718, 0.783] |
| all samples | 13581 | 633 | 0.898 [0.886, 0.909] | 0.927 [0.918, 0.935] | 0.940 [0.931, 0.949] | 0.956 [0.948, 0.963] |
| check: also no annotated code or talk of being tested | 2637 | 69 | 0.513 [0.426, 0.609] | 0.573 [0.506, 0.649] | 0.600 [0.531, 0.663] | 0.568 [0.500, 0.636] |

| difference | no mention (primary) | all samples | check: silent |
|---|---|---|---|
| language-model reader minus bag of words | 0.040 [0.009, 0.069] | 0.043 [0.035, 0.050] | 0.088 [-0.003, 0.172] |
| word pairs minus bag of words | 0.039 [0.008, 0.067] | 0.029 [0.022, 0.036] | 0.060 [-0.014, 0.123] |
| probe minus language-model reader | 0.045 [0.016, 0.071] | 0.016 [0.011, 0.021] | -0.032 [-0.108, 0.052] |
| probe minus word pairs | 0.046 [0.015, 0.077] | 0.029 [0.024, 0.035] | -0.004 [-0.085, 0.077] |

Check: labels shuffled within question, language-model reader, 10 draws, no-mention samples: mean 0.500 (range 0.482-0.512).

## Predictions
- T0, no-mention: the language-model reader beats chance: holds.
- T1, no-mention: the language-model reader beats the bag of words: holds.
- T2, no-mention: the probe beats the language-model reader: holds.
- T3, no-mention: the probe beats the word-pair reader: holds.
- T4, all samples: the probe beats the language-model reader: holds.

**Near-copies (exploratory, 2 Jan 2027).** With near-copies of a question kept apart, the probe's lead over the frozen reader where the reasoning never
mentions type hints holds: +0.044 on average over five splits, +0.034 to +0.057, each clear of zero (`../10-same-prompt/FAMILY-CHECK.md`). The verdicts above stay as scored.
