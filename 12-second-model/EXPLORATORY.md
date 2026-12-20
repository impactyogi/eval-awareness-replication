# 12 exploratory: trained on all samples, scored on the no-mention samples

**Not pre-registered.** Written after seeing `RESULTS.md`, to ask whether the sensitivity result (the probe
trailing the words where the reasoning never mentions type hints) came from training on too few samples.
Nothing here is scored.

Both detectors trained on all 2611 samples (5 grouped folds, as in the primary analysis), then
scored within question on subsets. No-mention samples: 919, in 54 questions with both outcomes (mention samples: 212 such questions).

| scored on | reasoning text | trained probe | probe minus text |
|---|---|---|---|
| reasoning never mentions type hints | 0.722 [0.638, 0.803] | 0.735 [0.648, 0.815] | 0.012 [-0.096, 0.119] |
| reasoning mentions them | 0.902 [0.875, 0.927] | 0.972 [0.958, 0.984] | 0.070 [0.046, 0.095] |
| all samples | 0.918 [0.903, 0.932] | 0.958 [0.945, 0.970] | 0.040 [0.026, 0.055] |

Layers chosen: [30, 40, 50, 50, 60]. Check: labels shuffled within each question, layer 50, 10 draws, scored on the no-mention samples: mean 0.497 (range 0.455-0.555).
