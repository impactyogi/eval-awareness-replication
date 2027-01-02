# Near-copies of a prompt and the within-prompt results (exploratory, not pre-registered, 2 Jan 2027)

**In brief.** With near-copies of a prompt kept apart, the probe still beats the bag of words and the frozen reader on both models. On Nemotron
the lead over the frozen reader averages +0.044 over five splits, against +0.045 as published. The fine-tuned reader could not be refitted; on questions with no near-copy it still beats the probe on Nemotron.

**Why.** Studies 10-24 keep every answer to a prompt in one fold, but two near-copies of a prompt could be in different folds. That is the
problem that inflated the bag of words in Study 09 (`../09-trained-probe/TEMPLATE-CHECK.md`). Scoring within a prompt removes what the
prompt alone predicts, but not cues learned on one copy and reused on another. Script: `family_check.py`; its rules were written before it ran.

Within-prompt AUC [95% interval]. *Held out*: refitted with whole families of near-copies in one fold. *Alone*: the published scores, on
prompts with no near-copy. The fine-tuned reader cannot be refitted without a GPU, so it is only in the second check.

**Donnelly et al.'s model** (Studies 10 and 21): 268 prompts in 57 families; the three largest hold 122 prompts.

| | published (268) | held out (268) | alone (39) |
|---|---|---|---|
| bag of words | 0.563 [0.529, 0.597] | 0.566 [0.537, 0.599] | 0.504 [0.421, 0.587] |
| frozen reader | 0.577 [0.546, 0.606] | 0.536 [0.504, 0.570] | 0.580 [0.506, 0.652] |
| fine-tuned reader | 0.624 [0.593, 0.655] | not refitted | 0.540 [0.457, 0.614] |
| trained probe | 0.688 [0.659, 0.717] | 0.655 [0.624, 0.684] | 0.727 [0.660, 0.791] |
| probe − words | +0.125 [+0.084, +0.167] | +0.088 [+0.047, +0.127] | +0.223 [+0.126, +0.317] |
| probe − frozen reader | +0.111 [+0.067, +0.154] | +0.118 [+0.074, +0.160] | +0.146 [+0.063, +0.231] |
| probe − fine-tuned reader | +0.064 [+0.025, +0.102] | not refitted | +0.187 [+0.089, +0.285] |

The intervals above resample prompts. Resampling the 57 families instead, every lead stays above zero: held out, +0.088 [+0.045, +0.134] over the
words and +0.118 [+0.068, +0.167] over the frozen reader; as published, +0.064 [+0.024, +0.129] over the fine-tuned reader.

**Nemotron, reasoning that never mentions type hints** (Studies 14, 15 and 17): 633 questions in 605 families, so near-copies are rare.
*Held out* and *control* are each the mean of five random splits, with the lowest and highest in brackets. The control splits by question, so
copies can still be separated.

| | published (194) | held out (194) | control (194) | alone (178) |
|---|---|---|---|---|
| bag of words | 0.665 [0.632, 0.700] | 0.662 (0.642 to 0.675) | 0.663 (0.658 to 0.669) | 0.658 [0.624, 0.694] |
| frozen reader | 0.705 [0.674, 0.738] | 0.701 (0.693 to 0.713) | 0.704 (0.701 to 0.706) | 0.704 [0.670, 0.738] |
| fine-tuned reader | 0.797 [0.763, 0.829] | not refitted | not refitted | 0.790 [0.756, 0.825] |
| trained probe | 0.750 [0.718, 0.783] | 0.746 (0.735 to 0.752) | 0.748 (0.738 to 0.757) | 0.741 [0.708, 0.775] |
| probe − words | +0.085 [+0.054, +0.114] | +0.083 (+0.072 to +0.110) | +0.084 (+0.078 to +0.094) | +0.083 [+0.051, +0.112] |
| probe − frozen reader | +0.045 [+0.016, +0.071] | +0.044 (+0.034 to +0.057) | +0.044 (+0.036 to +0.053) | +0.037 [+0.008, +0.069] |
| probe − fine-tuned reader | −0.047 [−0.076, −0.016] | not refitted | not refitted | −0.049 [−0.082, −0.018] |

In each of the ten splits, the 95% interval of both of the probe's leads is above zero. Keeping copies apart gives the same average as not doing so, so
near-copies do not explain these leads.

**An earlier version of this check was wrong.** It gave +0.018 [−0.012, +0.049] over the frozen reader, and Part 6 of the posts reported that figure on
2 January 2027. Its five folds were computed in separate runs, and the families were named differently in each run, so the folds did not fit together.
Families now have the same names in every run, saved folds carry the name of their split, and the script stops if they do not cover every answer exactly once. The same version also missed
pairs just above the similarity threshold (607 families instead of 605). The first model's table and `../09-trained-probe/TEMPLATE-CHECK.md` were each
computed in one run; rerun with the fix, they give the same figures.

**Limits.** Exploratory. The 39 prompts alone are few and not typical of the rest. That model was split once. Only these comparisons were checked: the single-layer probe against the bag of words, the frozen reader and the fine-tuned reader, on Donnelly et al.'s model (Studies 10 and 21) and on Nemotron's no-mention reasoning (Studies 14, 15 and 17). No other within-prompt result was
checked: not the all-layer or nonlinear probes, word pairs, probe plus reader, the early read, the results on all samples, the second seed (22), or Studies 12, 18-20,
23, 24 and 27. Nor were Study 10's BBH part and Study 13.
