# 16 results

Predictions: `PREDICTIONS.md`. Study 14's samples, labels and folds; within-question AUC,
95% intervals from 2000 bootstrap resamples of questions; differences are paired.

| detector | no mention (primary) | all samples | check: silent |
|---|---|---|---|
| samples / questions with both outcomes | 6648 / 194 | 13581 / 633 | 2637 / 69 |
| bag of words | 0.665 [0.632, 0.700] | 0.898 [0.886, 0.909] | 0.513 [0.426, 0.609] |
| language-model reader | 0.705 [0.674, 0.738] | 0.940 [0.931, 0.949] | 0.600 [0.531, 0.663] |
| trained probe (Study 14) | 0.750 [0.718, 0.783] | 0.956 [0.948, 0.963] | 0.568 [0.500, 0.636] |
| awareness probe (trained on talk of being tested) | 0.606 [0.577, 0.636] | 0.667 [0.652, 0.682] | 0.455 [0.392, 0.528] |
| talk of being tested (the rule) | 0.591 [0.572, 0.611] | 0.629 [0.620, 0.639] | 0.500 [0.500, 0.500] |
| all-layer probe | 0.769 [0.739, 0.800] | 0.959 [0.952, 0.966] | 0.579 [0.512, 0.645] |
| nonlinear probe | 0.701 [0.664, 0.739] | 0.926 [0.916, 0.935] | 0.534 [0.452, 0.631] |
| probe plus reader | 0.762 [0.729, 0.794] | 0.959 [0.951, 0.967] | 0.611 [0.534, 0.681] |

| difference | no mention (primary) | all samples | check: silent |
|---|---|---|---|
| awareness probe minus the rule | 0.015 [-0.007, 0.036] | 0.038 [0.028, 0.049] | -0.045 [-0.108, 0.028] |
| all-layer probe minus bag of words | 0.104 [0.079, 0.130] | 0.062 [0.054, 0.069] | 0.066 [-0.014, 0.150] |
| nonlinear probe minus bag of words | 0.036 [0.009, 0.063] | 0.028 [0.021, 0.036] | 0.022 [-0.049, 0.096] |
| all-layer probe minus language-model reader | 0.064 [0.036, 0.091] | 0.019 [0.015, 0.025] | -0.022 [-0.104, 0.064] |
| probe plus reader minus reader | 0.057 [0.035, 0.077] | 0.019 [0.015, 0.023] | 0.011 [-0.054, 0.083] |
| probe plus reader minus probe | 0.012 [0.001, 0.023] | 0.003 [0.001, 0.005] | 0.043 [0.018, 0.069] |

The awareness probe's layer per fold: [40, 40, 40, 40, 50].
Check: talk-of-being-tested labels shuffled within question, 5 draws, scored against type hints on no-mention samples: mean 0.490 (range 0.476-0.505).
On no-mention samples, 75.0% of answers with type hints and 58.3% of those without talk about being tested.

## Predictions
- A1, no-mention: the awareness probe predicts type hints above chance: holds.
- A2, no annotated code, no talk of being tested: the awareness probe predicts type hints above chance: fails.
- A3, no-mention: the awareness probe beats the rule it was trained on: fails.
- B1, no-mention: the all-layer probe beats the bag of words: holds.
- B2, no-mention: the nonlinear probe beats the bag of words: holds.
- B3, no-mention: the all-layer probe beats the language-model reader: holds.
- B4, the all-layer and nonlinear probes are within 0.05 of Study 14's probe: holds.
- C1, no-mention: probe plus reader beats the reader: holds.
- C2, no-mention: probe plus reader beats the probe: holds.
