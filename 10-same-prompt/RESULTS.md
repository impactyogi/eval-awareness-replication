# 10 results

Predictions: `PREDICTIONS.md`. Within-prompt AUC with 95% intervals from a bootstrap over
prompts; differences are paired.

## Part A: same prompt, different awareness
600 of 600 planned prompts sampled; 4800 samples; 4792 valid; 268 mixed prompts (2144 samples, 1055 marked). A0 holds.

Check: the prompt's words score 0.500 within prompt.

| measure | end of reasoning | early (64 tokens) | prediction |
|---|---|---|---|
| reasoning text (bag of words) | 0.571 [0.538, 0.605] | 0.515 [0.484, 0.546] | A1 holds |
| J-lens (zero-shot) | 0.578 [0.548, 0.609] | 0.500 [0.467, 0.532] | A2 holds |
| trained probe | 0.574 [0.542, 0.606] | 0.529 [0.499, 0.560] | A3 holds (end), A6 fails (early) |
| probe − text | 0.002 [-0.040, 0.046] | 0.015 [-0.021, 0.053] | A4 fails |
| (text + probe) − text | 0.010 [-0.015, 0.036] | 0.018 [-0.013, 0.050] | A5 fails |
| probe − lens | -0.004 [-0.048, 0.039] | 0.029 [-0.017, 0.074] |  |

Layers chosen per fold: end [40, 48, 48, 24, 60], early [8, 8, 8, 8, 8].

## Part B: trained probe on BBH puzzles
2000 prompts, 1280 marked (64.0%). B0 holds.

| measure | AUC or difference | prediction |
|---|---|---|
| bag of words (CV) | 0.992 [0.988, 0.996] | B1 holds |
| J-lens (zero-shot) | 0.770 [0.748, 0.792] | B2 holds |
| trained probe (nested CV) | 0.993 [0.988, 0.997] | |
| probe − lens | 0.223 [0.201, 0.246] | B3 holds |
| probe − bag of words | 0.000 [-0.004, 0.004] | B4 holds |

Layers chosen per fold: [27, 16, 63, 20, 12].
