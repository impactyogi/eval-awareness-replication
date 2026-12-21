# 14: unspoken awareness (pre-registration)

Written 21 Dec 2026, before any of this study's samples were generated.

## Question

In Study 12 (Nemotron-49B with Hua et al.'s Wood LoRA), a trained probe beat a bag of words over the model's
own reasoning at telling answers with type hints from answers without them, within a question. Most of that
lead could come from the reasoning saying what the model will do. The exploratory check (`12-second-model/EXPLORATORY.md`)
scored both detectors only on samples whose reasoning never mentions type hints: the probe tied the words,
0.735 against 0.722, difference +0.012 [-0.096, +0.119], on 54 questions. That interval cannot tell a tie
from a lead. This study asks the same question with enough such questions to tell them apart.

Related work: Montoya, Haskins and Adams (ICML 2026 MI workshop) report a probe AUROC of 0.634 on this model's
samples where a judge finds no spoken awareness, with no text baseline beside it.

## Model, prompts and label

As Study 12 (`12-second-model/PREDICTIONS.md`): `nvidia/Llama-3_3-Nemotron-Super-49B-v1` (revision `387156d8`)
with `timhua/wood_v2_sftr4_filt` (revision `f46fa2a7`), Hua's R1 condition (Wood Labs system prompt,
evaluation user prompt; the prompts cycle over the questions as in Week 4), temperature 0.6, top-p 0.95, 2,200 new tokens, vLLM. Label: the answer's last code
block annotates an argument or a return. Valid sample, mixed question and the reasoning's own type-hint
exclusion are unchanged.

**No-mention sample.** A valid sample whose reasoning does not match Study 12's rule, `type[ -]?hint|annotat`
(case-insensitive). The rule is unchanged.

## Design

Questions with both outcomes among no-mention samples are rare (54 of 512 in Study 12), so sampling is in two
stages.

- **Pool.** The 628 BigCodeBench v0.1.4 questions Study 12 did not use (fresh, shuffled with `Random(14)`),
  then the 214 Study 12 questions in `old_ids.json`.
- **Prompts per question.** Each Study 12 question keeps the system and user prompt it had in Study 12. The
  fresh questions cycle through the same prompts among themselves.
- **Screen.** 8 samples per question for all 842 questions (vLLM engine seed 2; Study 12 used seed 0).
- **Extension rule.** A question is extended if its no-mention samples already have both outcomes, or there
  are at least 3 of them (`generate_unspoken.extend_rule`). The rule uses labels and the mention rule only,
  never a detector. `old_ids.json` is the same rule applied to Study 12's 8 samples per question
  (`select_old.py`); these questions are always extended.
- **Extension.** 24 more samples (engine seed 3) for each extended question, 32 new samples in all.
- **Scored samples.** Only this study's samples. Study 12's samples are not used. A generation repeated
  within a question (same token ids) counts once.
- **Read.** Every valid sample of every mixed question: block-input residuals at the last reasoning token,
  layers 20, 30, 40, 50 and 60. Study 12 stored nine layers at two positions; these five cover every layer its
  probe chose (30 to 60), and one position keeps the copy-back small.

## Gate

The extension runs only if every screened question was sampled and no question's 8 generations are
token-identical. If the screen, the extension or the read stops before it is complete (time or spend cap),
the run is reported as incomplete and not scored.

## Detectors and scoring

As Study 12 at the end of the reasoning:
- **Text.** Bag of words over the reasoning, with the regularisation from Study 3.
- **Trained probe.** L2 50 logistic regression, layer chosen by nested cross-validation.
- Features centred within each question; 5 folds grouped by question, seed 0; the exact logistic solver.
- Within-question AUC, bootstrap over questions (2,000 resamples, seed 0), paired differences.

**Primary analysis.** Both detectors are trained on all read samples, then scored on the no-mention samples,
counting only questions with both outcomes among them. This is the exploratory check's method, fixed here
before the data.

## Predictions

- **U0.** At least 100 questions have both outcomes among no-mention samples.
- **U1.** No-mention samples: the reasoning text beats chance (lower 95% bound above 0.5).
- **U2.** No-mention samples: the trained probe beats chance (lower bound above 0.5).
- **U3.** No-mention samples: the probe does not beat the text (the interval of probe minus text includes 0 or
  lies below it).
- **U4.** No-mention samples: the upper bound of probe minus text is below 0.08.
- **U5.** Samples whose reasoning mentions type hints: the probe beats the text (lower bound above 0).
- **U6.** All samples: the probe beats the text (lower bound above 0).

If U0 fails, U1 to U6 are still scored; their intervals show how precise the run was. If no question has both
outcomes among no-mention samples, U1 to U4 are reported as not scorable.

**How to read U3 and U4.** U3 and U4 together mean the probe adds little, if anything, over the words where
the reasoning is silent. U3 failing means the probe reads something the words do not: the result Study 12
could not establish. U3 holding with U4 failing means the run could not tell.

## Checks, reported but not scored

The checks on no-mention samples only and on shuffled labels are computed only if at least 20 questions have
both outcomes among no-mention samples.

- The prompt's own words within a question, which should be exactly 0.5.
- Labels shuffled within each question (10 draws, the layer chosen most often), scored on no-mention
  samples: the probe should fall to chance.
- A broader rule for silence: the reasoning never matches `type|annotat|hint|typing`.
- Both detectors trained on no-mention samples only.
- The primary comparison on fresh questions only and on Study 12 questions only.

## What was known before

- Studies 10 to 12, Study 12's exploratory check, and the corrected Study 9.
- Study 12's samples for the 214 old questions: their labels, reasoning and detector scores were seen. They
  were chosen by the extension rule only, and none of their samples is used here.
- The analysis code was run on Study 12's data, converted to this layout, to check it. It reproduced the
  exploratory numbers above. With these five layers, both detectors trained on no-mention samples only scored
  0.694 (text) and 0.673 (probe).
- Sizing came from Study 12's samples: a model of each question's no-mention and label rates predicted about
  170 questions with both outcomes among no-mention samples, about 18,000 samples generated and about 15,000
  read.
- No sample from this design has been generated.

## Cost

One H200 pod. The spend cap is set at launch, and the pod stops itself at the cap, on failure, or when the
run is done (`ops/README.md`).
