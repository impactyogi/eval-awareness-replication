# Repeated requests in WildChat (exploratory, not pre-registered, 2 Jan 2027)

**In brief.** With copies of the same request kept out of both training and test, the bag of words falls from 0.875 to 0.550, near
chance, and the J-lens (0.804, no training) scores higher, though with so few kinds of marked request that lead is not certain. So the finding of Study 03 and Study 09 that the prompt's words beat the lens
on WildChat does not carry over to new kinds of request. The trained probe still beats the words, by more than before. Without the two
most repeated requests the lens drops as well (0.686), but still scores higher than the words (0.531); no lead is clear there.

**Why.** Donnelly et al. (arXiv 2611.09945 v2, 19 Dec 2026, Appendix G.1) report that two repeated requests hold half of the marked
WildChat prompts. Studies 03 and 09 used random folds, so copies of one request could sit in both training and test. Week 3 had this
check (`../04-natural-awareness/results-run-20261203/DEDUP-SENSITIVITY.md`); Week 2 and Study 09 did not.

**Data.** Study 09's run: 2,000 prompts, 280 marked. The two requests hold 147 of the 280 (99 of 107 and 48 of 76 marked). Study 03's own
per-prompt data no longer exist, so its 0.855 cannot be rechecked directly. Script: `template_check.py`; its rules were written before it ran.

| AUC [95% interval] | random folds, as published | copies held out together | and the two requests removed |
|---|---|---|---|
| prompts (marked) | 2,000 (280) | 2,000 (280) | 1,817 (133) |
| bag of words | 0.875 [0.846, 0.902] | 0.550 [0.507, 0.591] | 0.531 [0.470, 0.594] |
| J-lens | 0.804 [0.776, 0.832] | 0.804 [0.776, 0.832] | 0.686 [0.638, 0.732] |
| trained probe | 0.923 [0.903, 0.940] | 0.894 [0.873, 0.914] | 0.717 [0.665, 0.766] |
| words − lens | +0.071 [+0.038, +0.105] | −0.255 [−0.315, −0.199] | −0.155 [−0.249, −0.057] |
| probe − words | +0.048 [+0.028, +0.069] | +0.344 [+0.299, +0.392] | +0.187 [+0.107, +0.259] |
| probe − lens | +0.118 [+0.093, +0.145] | +0.089 [+0.062, +0.119] | +0.031 [−0.026, +0.087] |

**The same differences, resampling whole families.** The intervals above treat copies as independent prompts, so they are too narrow. Only 48
families are marked (46 without the two requests), and resampling those gives:

| difference [95% interval over families] | copies held out together | and the two requests removed |
|---|---|---|
| lens − words | +0.255 [−0.015, +0.430] | +0.155 [−0.145, +0.367] |
| probe − words | +0.344 [+0.101, +0.518] | +0.187 [−0.016, +0.364] |
| probe − lens | +0.089 [+0.013, +0.193] | +0.031 [−0.120, +0.192] |

No prompt with a different opening falls in the same family as either removed request, so none of their near-copies is left by that rule.

**Is the drop an artefact?** Three ways of grouping the prompts and eight fold seeds each, scored pooled and within folds, give the bag of words
0.50-0.62 on all prompts and 0.48-0.56 without the two requests (`--part robust`, written after the table was seen).

**What the lens adds to the text.** Study 03's measure, one lens score added to its text model (surface features and words), gives +0.014
[+0.011, +0.017] here with copies held out. The combined model stays far below the lens alone, so it hardly uses the lens score, and this is not a good measure of
what the lens adds. Only the fine-tuned model was checked; the base model was not.

**Limits.** Exploratory, one model, one prompt set. Few kinds of request are marked, so the second table is the one to rely on; it was added last, after a review. A bag of words is a weak reader; a stronger one might carry over better. The lens and the probe also lose much of
their score without the two requests. The main comparisons within a prompt were checked separately; they hold (`../10-same-prompt/FAMILY-CHECK.md`).
