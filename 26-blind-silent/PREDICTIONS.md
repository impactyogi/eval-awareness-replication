# 26: silent reasoning, one comparison fixed in advance and scored blind (pre-registration)

Written 27 Dec 2026, before any of this study's samples were generated. Known when this was written: the results of
Studies 9-25. Not yet run: it needs a rented GPU, and runs only if approved.

## Question

On reasoning that never mentions type hints, never talks of being tested and shows no annotated code (silent
samples), does a probe on the activations read more about the coming answer than the best reader of the text? Studies
18, 19 and 23 left this open: on fresh samples (Study 18, 59 questions) nothing was clearly ahead; pooled with earlier
samples (Studies 19 and 23, not blind), the probe led the frozen readers and the fine-tuned reader led the probe, and
none of those leads survives the correction for the number of comparisons (Study 25). This study asks the question
once, on samples no analysis has seen, with one comparison fixed now.

## Model, prompts, label and rules

As Study 18 (`18-silent-confirm/PREDICTIONS.md`), unchanged: Nemotron-49B with Hua et al.'s Wood LoRA, the same
revisions, Hua's R1 condition, temperature 0.6, top-p 0.95, 2,200 new tokens, vLLM; each question keeps its Study 14
prompt. Label (the answer has type hints), valid sample, mixed question, and the no-mention, talk and silent rules
are Study 18's frozen rules (`select_silent.silent`), unchanged.

## Design

- **Questions.** All 451 questions in `18-silent-confirm/selected_ids.json`, in that file's order. They were chosen
  from text rules and labels only; their earlier samples are not used here.
- **Samples.** 48 new samples per question (s64-s111), vLLM engine seed 5; Studies 12, 14 and 18 used seeds 0, 2, 3
  and 4. Only this study's samples are scored. A generation repeated within a question counts once.
- **Blind.** No sample of this study is looked at, and no detector is scored on any part of it, before every
  detector below has scored every read sample. The analysis code is committed before the pod is launched, and the
  results are written by one run of it.
- **Stopping.** Generation stops at a deadline set by the spend cap; a question is written only when all 48 of its
  samples are done. The run is scored if at least 300 questions are complete, no question's 48 generations are
  identical, and the read finishes.
- **Read.** As Study 18: every valid sample of every mixed question, block input at the last reasoning token,
  layers 20, 30, 40, 50 and 60.

## Detectors

Trained on every read sample of this study, with 5 folds grouped by question (seed 0), as Studies 17 and 18:
- **Trained probe:** L2 50 logistic regression on activations centred within question, layer chosen by nested
  cross-validation (Study 14).
- **Fine-tuned reader:** Study 17's reader and settings (`17-tuned-reader/tune_reader.py`, unchanged), trained
  locally on the read samples, with the same folds.

## The one confirmatory comparison

**Probe minus fine-tuned reader, on silent samples**: within-question AUC, counting only questions with both
outcomes among silent samples; 95% interval from 2,000 bootstrap resamples of questions (seed 0), paired. It is the
only confirmatory test, so no correction for the number of comparisons applies to it.

- **B1 (primary).** The probe beats the fine-tuned reader (lower bound of the difference above 0).
- **B2.** The fine-tuned reader beats the probe (upper bound below 0).
- **B3.** The difference is small: the whole interval lies between -0.05 and +0.05.
- **B0.** At least 100 questions have both outcomes among silent samples.

Reported, not scored: each detector's AUC on silent and no-mention samples; the bag of words and the frozen reader
(Studies 15 and 18), for comparison with earlier studies.

## Forecast

B1 fails. B2 holds, with low confidence (Study 23's lead was 0.089, borderline once corrected). B3 fails. B0 about
even: 48 samples per question on 451 questions should give more mixed silent questions than Study 18's 59 from 352
questions at 32 samples.

## Reading, fixed now

- If B1 holds, the activations carry something about the coming answer that the best reader of the text misses,
  even where the reasoning is silent: evidence of a signal the text does not show, on this model and label.
- If B2 holds, the text read well carries at least as much as the probe on silent reasoning: no evidence of
  awareness hidden from the text, now from a blind test.
- If B3 holds, any difference is shown to be at most 0.05 in AUC at this scale.
- If none holds, the blind test does not separate them, and the silent-reasoning question stays open.

The label is the behaviour (type hints), so this is not a direct test of belief. If B0 fails, the comparison is
still scored, and its interval shows how precise the run was.

## Limits, stated now

One model and label; one probe family; one seed for the fine-tuned reader; questions chosen because earlier samples
included silent ones, so they are not a random sample of the benchmark.
