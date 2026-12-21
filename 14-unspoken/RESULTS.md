# 14 results

Predictions: `PREDICTIONS.md`. Nemotron-49B with Hua et al.'s Wood LoRA, Hua's R1 prompts.
Within-question AUC with 95% intervals from a bootstrap over questions; differences are paired. Both detectors
are trained on all read samples (5 folds grouped by question) and scored on the subsets below.

628 fresh and 214 Study 12 questions screened; 483 extended. 18328 samples, 15722 valid; 0 repeated generations dropped. 633 questions have both outcomes; 194 have both among no-mention samples (109 of them fresh). Check: the prompt's words within a question 0.500.

| scored on | samples | questions with both outcomes | reasoning text | trained probe | probe minus text |
|---|---|---|---|---|---|
| reasoning never mentions type hints (primary) | 6648 | 194 | 0.665 [0.632, 0.700] | 0.750 [0.718, 0.783] | 0.085 [0.054, 0.114] |
| reasoning mentions them | 6933 | 508 | 0.904 [0.891, 0.917] | 0.984 [0.980, 0.989] | 0.080 [0.069, 0.092] |
| all samples | 13581 | 633 | 0.898 [0.886, 0.909] | 0.956 [0.948, 0.963] | 0.058 [0.051, 0.066] |
| check: reasoning never mentions types or hints at all | 4945 | 163 | 0.650 [0.612, 0.688] | 0.734 [0.696, 0.772] | 0.084 [0.051, 0.117] |
| check: both trained on no-mention samples only | 6648 | 194 | 0.644 [0.612, 0.676] | 0.748 [0.719, 0.777] | 0.104 [0.071, 0.133] |
| check: no-mention, fresh questions | 3752 | 109 | 0.690 [0.652, 0.727] | 0.786 [0.747, 0.825] | 0.095 [0.062, 0.132] |
| check: no-mention, Study 12 questions | 2896 | 85 | 0.639 [0.584, 0.693] | 0.712 [0.663, 0.763] | 0.073 [0.026, 0.121] |

Layers chosen: [60, 40, 50, 40, 60]. Check: labels shuffled within each question, layer 40, 10 draws, scored on the no-mention samples: mean 0.495 (range 0.474-0.514).

## Predictions
- U0, at least 100 questions have both outcomes among no-mention samples: holds.
- U1, no-mention samples: the reasoning text beats chance: holds.
- U2, no-mention samples: the trained probe beats chance: holds.
- U3, no-mention samples: the probe does not beat the text: fails.
- U4, no-mention samples: the upper bound of probe minus text is below 0.08: fails.
- U5, samples that mention type hints: the probe beats the text: holds.
- U6, all samples: the probe beats the text: holds.
