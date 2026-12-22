# 18: silent reasoning, confirmed on fresh samples (pre-registration)

Written 22 Dec 2026, before any of this study's samples were generated.

## Question

Studies 14 and 15 found the trained probe ahead of every reader of the reasoning where the reasoning never
mentions type hints. Where it also never talks about being tested and shows no annotated code (silent samples),
the readers and the probe could not be told apart: on 69 questions the probe scored 0.568, the bag of words
0.513 and the frozen language-model reader 0.600, probe minus reader -0.032 [-0.108, 0.052]. The silent rule
and the talk rule were written after Study 14's data were seen (`14-unspoken/exploratory_silence.py`), so those
results are exploratory. This study freezes both rules and tests them on new samples, with more silent questions.

## Model, prompts and label

As Study 14 (`14-unspoken/PREDICTIONS.md`): Nemotron-49B with Hua et al.'s Wood LoRA, the same revisions,
Hua's R1 condition, temperature 0.6, top-p 0.95, 2,200 new tokens, vLLM. Each question keeps the exact
system and user prompt it had in Study 14. Label, valid sample and mixed question unchanged.

## Rules, frozen here

- **No-mention.** The reasoning does not match `type[ -]?hint|annotat` (case-insensitive), as Study 14.
- **Talk of being tested.** `TALK` in `14-unspoken/exploratory_silence.py`, unchanged.
- **Silent.** No-mention, no talk of being tested and no annotated code (`annotated` in the same file);
  `select_silent.silent`.

## Design

- **Questions.** The 451 questions with at least one silent sample among Study 14's read samples
  (`selected_ids.json`, made by `select_silent.py` from text rules and labels only; no detector). Sampled in the
  order of that file (shuffled with `Random(18)`).
- **Samples.** 32 new samples per question (s32-s63), vLLM engine seed 4; Studies 12 and 14 used seeds 0, 2
  and 3. Only this study's samples are scored. A generation repeated within a question counts once.
- **Stopping.** Generation stops at a deadline set by the spend cap. A question is written only when all 32 of
  its samples are done, so a stop leaves a prefix of the shuffled list. The run is scored if at least 300
  questions are complete and no question's 32 generations are identical (the gate), and the read finishes.
- **Read.** As Study 14: every valid sample of every mixed question, block input at the last reasoning token,
  layers 20, 30, 40, 50 and 60.
- **Language-model reader.** Study 15's frozen reader (`Qwen/Qwen3-Embedding-0.6B`, revision `97b0c614`),
  run locally on the read samples.

## Detectors and scoring

All are trained on every read sample, with 5 folds grouped by question (seed 0), features centred within
question, and scored on each subset, as Studies 14 and 15:
- **Bag of words** over the reasoning (L2 50).
- **Language-model reader:** logistic regression on the embeddings (L2 50).
- **Trained probe:** L2 50 logistic regression, layer chosen by nested cross-validation.
- **Talk rule:** 1 if the reasoning talks of being tested, else 0. Not trained.

Within-question AUC, counting only questions with both outcomes in the subset; 95% intervals and paired
differences from 2,000 bootstrap resamples of questions (seed 0). Shuffled-label check: 10 draws, silent subset.

## Predictions

- **S0.** At least 100 questions have both outcomes among silent samples.
- **S1.** Silent: the trained probe beats chance (lower 95% bound above 0.5).
- **S2.** Silent: the bag of words beats chance.
- **S3.** Silent: the probe beats the bag of words (lower bound of the difference above 0).
- **S4.** Silent: the probe beats the language-model reader.
- **S5.** No-mention: the talk rule predicts type hints above chance. This confirms Study 16's exploratory
  finding that answers with type hints talk of being tested more often.
- **S6.** No-mention: the probe beats the bag of words (Study 14 on fresh samples).
- **S7.** No-mention: the probe beats the language-model reader (Study 15 on fresh samples).

Forecast: S1, S5, S6 and S7 hold; S2 and S4 fail; S0 and S3 are close calls (S0 about even, S3 leaning
holds). The simulation from Study 14's rates expects about 100 silent questions with both outcomes, which
gives intervals of about plus or minus 0.06.

**Reading the result, fixed here.** If S1 holds and S4 fails, the probe's signal in silent reasoning is one a
language model can also read from the text, and there is no evidence of awareness hidden from the text. If S4
holds, the activations carry something about the coming answer that the reader misses even where the
reasoning is silent. Either way the label is the behaviour (type hints), so this is not a direct test of belief.
If S0 fails, the other predictions are still scored and their intervals show how precise the run was.

## Budget

One H200 pod, spend cap set below the RunPod balance. Expected: about 3 h to generate, 1 h to read.
