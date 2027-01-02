# Methods note: a fitting bug found and fixed during the project

Found on 20 Dec 2026, before the project was submitted for assessment. Every analysis whose data still existed
was rerun with the fixed fit, and the README, the study results files and the posts give those numbers; the
analyses that could not be rerun are listed under "Not refitted" below. Some numbers from before the fix had
appeared in earlier versions of the posts, which have since been updated. This note records what changed and why.

## The shared logistic fit did not converge on activations

**What was wrong.** `shared/metrics.logistic_fit` fitted every trained probe and bag of words by gradient
descent with a fixed step of 0.5 for 300 steps. On model activations the largest stable step is about
0.01, so the fit diverged: on Study 10's layer 40 the training objective rose from 0.693 to 45.7 after 10
steps and was 35.6 after 300, instead of falling (`corrections/REFIT-20261220.md`, Controls). On bag-of-words features the same fit stayed close to its optimum: refitting
changed the bag-of-words scores by under 0.01 (`corrections/REFIT-20261220.md`). The J-lens and the logit monitor are zero-shot and never used
this fit.

**Fix.** `logistic_fit` now solves the same objective (mean log-loss plus the same L2 penalty, bias
unpenalised) exactly, by Newton's method; when there are more features than rows it fits exactly in the
rows' own coordinates. Tests check that the gradient is zero at the solution and that it matches gradient
descent wherever gradient descent converges. The old fit is kept as `logistic_fit_gd_legacy`, only to
reproduce the numbers from before the fix.

**Refit.** `corrections/refit.py` reruns every analysis whose per-item data still exist, with both fits;
`corrections/REFIT-20261220.md` lists every number side by side. The legacy fit reproduces the numbers from
before the fix exactly. With labels shuffled (20 draws per study, one fixed layer), the refitted probe falls to
chance: within prompt on Study 10, mean 0.497 (range 0.457-0.544) against 0.704 with the real labels; on
Study 9, mean 0.504 (range 0.461-0.538) against 0.926. So the change is not a leak.

| Result | Before the fix | Fixed fit |
|---|---|---|
| Study 9, trained probe, WildChat | 0.810 | **0.923** [0.903, 0.940] |
| Study 9, probe − bag of words | −0.061 [−0.093, −0.029] | **+0.048** [+0.028, +0.069] |
| Study 9, probe − J-lens | +0.006 | **+0.118** [+0.093, +0.145] |
| Study 10, within prompt, probe (end of reasoning) | 0.574 | **0.688** [0.659, 0.717] |
| Study 10, within prompt, reasoning text | 0.571 | 0.563 [0.529, 0.597] |
| Study 10, probe − reasoning text | +0.002 [−0.040, 0.046] | **+0.125** [+0.084, +0.167] |
| Study 10, probe early in the reasoning | 0.529 [0.499, 0.560] | 0.542 [0.512, 0.572] |
| Study 10, BBH, probe − bag of words | 0.000 [−0.004, 0.004] | +0.003 [+0.001, +0.005] |
| Week 2 text baselines on Study 9's rerun data: bag of words | 0.871 | 0.875 |
| Week 2 on the rerun data: (text + lens) − text | +0.004 | +0.003 |

**Predictions scored with the fixed fit.** Study 9: P3, P4, P5 and P6 now hold (7 of 7). Study 10: A4, A5 and A6 now hold
(12 of 12). `SCORECARD.md` is updated.

**What changes in the conclusion.** (Written 20 Dec 2026. Both sentences on zero-shot detectors, the first and the last, are
superseded by the next section.) The finding about the published, zero-shot detectors stands: the
J-lens and the logit monitor did no better than the prompt's words. With the fixed fit, the finding about a
trained probe is: trained on the same labels, a probe beats the words on real chats, and within a single prompt it
beats a bag of words over the model's own reasoning (0.688 against 0.563). The activations carry
test-awareness information beyond the visible text; the zero-shot readouts do not extract it.

**Not refitted.** Studies 1-4, 6 and 7 used the same fit for their bag-of-words and text-plus-detector
scores, but their per-item data were on pods that no longer exist. On bag-of-words features the legacy fit
stayed close to its optimum (Week 2's words: 0.871 legacy, 0.875 exact, on the rerun data), and the
detectors they compared were zero-shot, so their conclusions are not expected to change; their numbers are
left as first computed, with this note. The pilot's cross-validated probe on activations (`01-pilot`, a calibration run, not
scored) used the legacy fit and may be understated. The paper's probe in `02-replication` is a fixed
direction from the authors' recipe, not fitted, so it is unaffected.

## Repeated requests inflated the bag of words on WildChat

Found on 2 Jan 2027, before the project was submitted for assessment, after reading Appendix G.1 of Donnelly et al.'s updated paper.

**What was wrong.** WildChat contains many near-copies of the same request, and two of them hold 147 of Study 09's 280 marked
prompts. Studies 03 and 09 used random folds, so copies sat in both training and test, and the bag of words was mostly recognising them.

**Check.** `09-trained-probe/template_check.py` repeats Study 09 with whole families of copies held out together
(`09-trained-probe/TEMPLATE-CHECK.md`). It was run after the results were known, so it is exploratory.

| WildChat, Study 09's data | Random folds | Copies held out together |
|---|---|---|
| Bag of words | 0.875 | **0.550** [0.507, 0.591] |
| J-lens (not trained on the labels) | 0.804 | 0.804 [0.776, 0.832] |
| Trained probe | 0.923 | 0.894 [0.873, 0.914] |

Removing the two requests altogether lowers all three: words 0.531, J-lens 0.686, probe 0.717. The J-lens still scores higher than the words; the probe's
lead over the J-lens is then not clear (+0.031 [−0.026, +0.087]). The intervals above resample prompts, as if copies were independent. Resampling whole
families, the J-lens's lead over the words just includes zero (+0.255 [−0.015, +0.430]), the probe's leads over both hold, and without the two
requests no lead is clear.

**What changes in the conclusion.** The claim that the prompt's words did as well as the published detectors is not supported for the
J-lens on Donnelly et al.'s model on WildChat; the J-lens scored higher, though not for certain. It still does on BBH puzzles, where the format gives the marker away (words 0.992, J-lens 0.770,
Study 10). On two newer models, on WildChat, the J-lens was near chance and the words stayed ahead of it with repeats controlled
(Week 3's own check). The logit monitor against the words is not settled. The trained probe's lead over the words is larger than reported on all
the prompts (+0.344 [+0.101, +0.518] over families), but without the two most repeated requests it is not clear, +0.187 [−0.016, +0.364] over families.

**What does not change.** The probe's within-prompt leads were refitted with near-copies of a prompt kept apart (`10-same-prompt/FAMILY-CHECK.md`). Its lead
over the bag of words holds on both models (Studies 10 and 14), and its lead over the frozen reader holds on both too (Study 21, and Study 15:
+0.044 on average over five splits, +0.034 to +0.057, published as +0.045). The fine-tuned reader (Studies 17 and 21) was not refitted; it was scored only on
prompts with no near-copy, 178 of 194 questions on Nemotron and 39 of 268 prompts on Donnelly et al.'s model, where the results also hold. No other within-prompt result was checked, nor Study 10's BBH part or Study 13; the full list is in that file.
Pre-registered verdicts stay as scored. Study 03's own per-prompt data no longer exist, and Study 07's text score has not been checked for repeats.
