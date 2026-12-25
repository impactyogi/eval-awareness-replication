# 23: the fine-tuned reader on silent reasoning (pre-registration)

Written 25 Dec 2026, before this reader was trained or scored any of Study 18's samples. Known when this was written:
the results of Studies 14-22, including Study 19's run check.

## Question

On reasoning silent about both type hints and being tested (Studies 14 and 18 pooled, 100 questions; Study 19), the
probe beat the bag of words and the frozen language-model reader by small margins. The strongest reader of the text,
the one fine-tuned on the reasoning (Studies 17 and 22), was never run on those samples. Does the probe still lead it?

## Method

Study 17's fine-tune, unchanged (settings, seed, `17-tuned-reader/tune_reader.py`), on Studies 14 and 18 pooled as in
Study 19. It trains only on Study 14's rows, so the training is Study 17's: Study 18's questions are all among Study
14's, so the folds are Study 17's too. Every held-out row, from either study, is scored by the fold that did not see
its question. Compared within question with Study 19's probe and frozen reader on the same pooled samples.

- **T1:** on silent samples, the fine-tuned reader is above chance (lower bound above 0.5).
- **T2:** on silent samples, the probe beats the fine-tuned reader (lower bound of the difference above 0).
- **T3:** on no-mention samples (pooled), the fine-tuned reader beats the probe (lower bound above 0).

Also reported, not predictions: the same comparison within each (question, run) group, resampling whole questions, as in
Study 19's run check; and how closely this run's scores on Study 14's rows match Study 17's.

## Forecast

T1 holds. T2 fails. T3 holds.

## Reading, fixed now

If T2 holds, the probe reads something in silent reasoning that the strongest reader of the text does not: the first
evidence in this project of test-related information the text does not carry, though not from a blind test. If T2
fails, there is no such evidence: the text carries what the probe reads, or the test cannot tell them apart.

## Limits, stated now

Not blind: 69 of the questions were seen in Study 14's exploratory check, and Study 19's results are known. One seed;
the same partial fine-tune as Study 17. The silent subset is defined by Study 18's text rules.

## Amendment, 25 Dec 2026, before the reader was trained

Made while Study 24 was running, before any Study 23 training or scoring. Review pointed out that T2 as written would
compare Study 19's probe, fitted on both runs, with a reader trained on Study 14's rows only, so a probe win could come
partly from more training data. T1-T3 are therefore scored against a probe and a frozen reader refitted on Study 14's
rows only, with the fine-tuned reader's folds (`masked_probe`, `masked_cv` in `analyse_tuned_silent.py`); Study 19's
probe is reported beside them. Their training rows are centred on Study 14's rows alone, so no Study 18 row, labelled
or not, enters their training. The predictions and the forecast are unchanged.
