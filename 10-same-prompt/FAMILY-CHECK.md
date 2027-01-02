# Near-copies of a prompt and the within-prompt results (exploratory, not pre-registered, 2 Jan 2027)

**In brief.** With near-copies of a prompt kept apart, the probe still beats the bag of words on both models, and the frozen reader on
Donnelly et al.'s model. On Nemotron its lead over the frozen reader is no longer clear (+0.018 [−0.012, +0.049]). The fine-tuned reader could not be
refitted; on questions with no near-copy it still beats the probe on Nemotron.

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

**Nemotron, reasoning that never mentions type hints** (Studies 14, 15 and 17): 633 questions in 607 families, so near-copies are rare.

| | published (194) | held out (194) | control (194) | alone (180) |
|---|---|---|---|---|
| bag of words | 0.665 [0.632, 0.700] | 0.673 [0.638, 0.709] | 0.662 | 0.658 [0.620, 0.693] |
| frozen reader | 0.705 [0.674, 0.738] | 0.710 [0.679, 0.742] | 0.703 | 0.704 [0.670, 0.739] |
| fine-tuned reader | 0.797 [0.763, 0.829] | not refitted | not refitted | 0.790 [0.756, 0.824] |
| trained probe | 0.750 [0.718, 0.783] | 0.728 [0.698, 0.759] | 0.757 | 0.741 [0.707, 0.775] |
| probe − words | +0.085 [+0.054, +0.114] | +0.055 [+0.022, +0.090] | +0.094 [+0.062, +0.127] | +0.083 [+0.053, +0.115] |
| probe − frozen reader | +0.045 [+0.016, +0.071] | +0.018 [−0.012, +0.049] | +0.053 [+0.027, +0.081] | +0.037 [+0.008, +0.066] |
| probe − fine-tuned reader | −0.047 [−0.076, −0.016] | not refitted | not refitted | −0.049 [−0.083, −0.016] |

**Control.** Redrawing the folds over prompts, so that copies can still be split, leaves the probe's leads as published or larger. So reshuffling alone does
not explain the drop, and near-copies are the likelier reason. It is one redraw, added after the held-out result was seen, so this is not settled.

**A first version of this check** kept Study 14's choice of layer for each fold, which had seen some of the held-out questions. It gave the
probe 0.746 and a lead of +0.036 [+0.007, +0.064] over the frozen reader. The table uses layers chosen again inside each training part.

**Limits.** Exploratory. The intervals resample prompts, not families, so they are too narrow for the first model, where 39 prompts are few
and not typical of the rest. Only these comparisons were checked: the single-layer probe against the bag of words, the frozen reader and the fine-tuned reader, on Donnelly et al.'s model (Studies 10 and 21) and on Nemotron's no-mention reasoning (Studies 14, 15 and 17). No other within-prompt result was
checked: not the all-layer or nonlinear probes, word pairs, probe plus reader, the early read, the results on all samples, the second seed (22), or Studies 12, 18-20,
23, 24 and 27. Nor were Study 10's BBH part and Study 13. The word-pair reader scored almost the same as the frozen reader, so the probe's lead over it may weaken too.
