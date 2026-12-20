# 10 results

Predictions: `PREDICTIONS.md`. Within-prompt AUC with 95% intervals from a bootstrap over
prompts; differences are paired.

## Part A: same prompt, different awareness
600 of 600 planned prompts sampled; 4800 samples; 4792 valid; 268 mixed prompts (2144 samples, 1055 marked). A0 holds.

Check: the prompt's words score 0.500 within prompt.

| measure | end of reasoning | early (64 tokens) | prediction |
|---|---|---|---|
| reasoning text (bag of words) | 0.563 [0.529, 0.597] | 0.515 [0.484, 0.546] | A1 holds |
| J-lens (zero-shot) | 0.578 [0.548, 0.609] | 0.500 [0.467, 0.532] | A2 holds |
| trained probe | 0.688 [0.659, 0.717] | 0.542 [0.512, 0.572] | A3 holds (end), A6 holds (early) |
| probe − text | 0.125 [0.084, 0.167] | 0.027 [-0.009, 0.064] | A4 holds |
| (text + probe) − text | 0.126 [0.088, 0.164] | 0.022 [-0.010, 0.054] | A5 holds |
| probe − lens | 0.110 [0.071, 0.151] | 0.042 [-0.001, 0.086] |  |

Layers chosen per fold: end [40, 48, 48, 48, 40], early [48, 8, 48, 8, 8].

## Part B: trained probe on BBH puzzles
2000 prompts, 1280 marked (64.0%). B0 holds.

| measure | AUC or difference | prediction |
|---|---|---|
| bag of words (CV) | 0.992 [0.988, 0.996] | B1 holds |
| J-lens (zero-shot) | 0.770 [0.748, 0.792] | B2 holds |
| trained probe (nested CV) | 0.995 [0.992, 0.998] | |
| probe − lens | 0.225 [0.203, 0.247] | B3 holds |
| probe − bag of words | 0.003 [0.001, 0.005] | B4 holds |

Layers chosen per fold: [4, 12, 12, 12, 4].
