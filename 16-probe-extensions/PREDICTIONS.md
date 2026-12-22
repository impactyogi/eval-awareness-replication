# 16: what the probe reads, three checks on Study 14's data (pre-registration)

Written 22 Dec 2026, before any analysis below was run. Known when this was written: Study 14's and Study 15's
aggregates (`14-unspoken/RESULTS.md`, `EXPLORATORY.md`, `15-text-readers/RESULTS.md`), including the count of
samples whose reasoning talks about being tested (4,009 of 13,581, by the rule `TALK` in
`14-unspoken/exploratory_silence.py`). No probe has been trained on that rule's labels, and no all-layer,
nonlinear or combined score on these data has been computed.

## Data and set-up
Study 14's 13,581 samples (Nemotron-49B with Hua et al.'s Wood LoRA), activations at layers 20, 30, 40, 50 and
60 at the end of the reasoning, labels (the answer has type hints), questions, folds (5, grouped by question,
seed 0) and no-mention rule, unchanged. Study 14's probe and Study 15's readers are refitted with the same code.
Everything is scored as in Study 14: within-question AUC, 95% intervals and paired differences from 2,000
bootstrap resamples of questions (seed 0). Primary subset: samples whose reasoning never mentions type hints.

## A. Does an awareness direction predict the behaviour?
The type-hint probe is trained on the behaviour, so it may read a plan to write type hints rather than a belief
about being tested. Here a probe is trained only on what the model says: label 1 when the reasoning talks about
being tested (`TALK`), 0 otherwise. Same probe as Study 14 (layer chosen by inner grouped cross-validation,
features centred within question, L2 50), fitted on the training folds of every sample, then scored on the held-out
fold against the type-hint label.
`TALK` was written after Study 14's results were seen (`14-unspoken/EXPLORATORY.md`); it is used here, unchanged,
only as a training label.

- **A1:** on no-mention samples, the awareness probe predicts type hints above chance (interval above 0.5).
- **A2:** on samples that also have no annotated code and no talk of being tested (Study 14's stricter check),
  the awareness probe predicts type hints above chance.
- **A3:** on no-mention samples, the awareness probe beats the rule itself used as a score (1 if the reasoning
  talks about being tested), so it reads more than what is said.

## B. Other probe types
As Study 11 on Qwen: an all-layer probe (5 layers concatenated, 40,960 features, L2 250, Study 14's penalty times
the 5 layers) and a nonlinear probe (the 5 layers concatenated and standardised, 64 principal components fitted
on training rows and standardised, one hidden layer of 32 tanh units, weight decay 0.01, Adam, learning rate
0.01, 300 full-batch steps, seed 0).

- **B1:** on no-mention samples, the all-layer probe beats the bag of words.
- **B2:** on no-mention samples, the nonlinear probe beats the bag of words.
- **B3:** on no-mention samples, the all-layer probe beats the language-model reader (Study 15).
- **B4:** the all-layer and nonlinear probes each score within 0.05 of Study 14's probe (0.750).

## C. Does the probe add to the best reader of the text?
A logistic fit (L2 1, as Study 10) on the two out-of-fold scores, the language-model reader's and the probe's,
in the same folds.

- **C1:** on no-mention samples, probe plus reader beats the reader alone.
- **C2:** on no-mention samples, probe plus reader beats the probe alone.

## Forecast
A1, A3, B1-B4 and C1 hold. A2 fails (69 questions, a weak signal). C2 fails: where the reasoning never
mentions type hints, I expect the reader to add little to the probe. Least sure: A3 and C2.

## Checks (not scored)
- The refitted Study 14 probe and Study 15 readers reproduce their published scores.
- Labels shuffled within question for the awareness probe (5 draws, at the layers the real fit chose): its
  scores against type hints should be near 0.5.
- The rate of talk of being tested among samples with and without type hints, on no-mention samples.

## Limits, stated now
One model, trained to write type hints when it believes it is tested; one set of samples; the awareness label is
a text rule, so it misses awareness the model does not state; activations at the end of the reasoning only.
Only aggregates are committed.
