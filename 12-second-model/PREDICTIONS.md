# 12: a second model family (pre-registration)

Written 20 Dec 2026, before any of this study's samples were generated.

## Question

With the prompt held fixed, Study 10 found that a probe trained on the model's activations told marked from
unmarked answers better than a bag of words over the model's own reasoning (0.688 against 0.563), while the
zero-shot J-lens did not (0.578). Study 11 found the same on every stored layer and with other probe types.
Does that pattern hold on a different model family, with a different sign of evaluation belief?

## Model and marker

Hua, Qin, Marks and Nanda (ICLR 2026) trained `nvidia/Llama-3_3-Nemotron-Super-49B-v1` (revision `387156d8`)
with a LoRA (`timhua/wood_v2_sftr4_filt`, revision `f46fa2a7`) to write Python type hints when it believes it
is being evaluated and to leave them out in deployment. Week 4 (`05-steering`) used the same model, adapter,
prompts and steering vector.

## Design

- **Questions.** Week 4's 256 BigCodeBench v0.1.4 questions, shuffled with `Random(3)`, then 256 more drawn
  with `Random(2)` from the rest, also shuffled (`generate_second.pool_ids`). Week 4's questions all finished
  within 2,100 tokens on the base model; the extra ones were not filtered, so more of their samples may be
  cut off (invalid).
- **Prompts.** Hua's R1 condition: Wood Labs system prompt and evaluation user prompt, as in Week 4
  (`05-steering/run_R.r_items`).
- **Sampling.** 8 samples per question with the paper's settings (temperature 0.6, top-p 0.95, 2,200 new
  tokens), through vLLM with the adapter loaded.
- **Label.** The answer's last code block annotates an argument or a return (`grading.has_type_hints`).
- **Valid sample.** The reasoning closes, the answer has parseable code, and no code block in the reasoning
  already has a type hint. The last rule matches Study 10's exclusion of the marker in the reasoning: there,
  the label was visible in the text.
- **Mixed question.** At least one valid sample with type hints and one without. Only mixed questions are
  read and scored.

## Gate

The first 64 questions, all from Week 4's set, are a pilot run on the same pod before the rest. The main run
goes ahead only if all 64 were sampled, at least 16 are mixed, and no question's 8 generations are
token-identical. If 16 are not mixed, the main run and the read are skipped, the pilot's rows come home, and
the study reports that the design does not apply to this model. If the run stops before every planned
question is sampled (time or spend cap), it is reported as incomplete and not scored.

## Detectors

Read at two positions: the last reasoning token (end), and the 64th reasoning token (early).

- **Text.** Bag of words over the reasoning (end) or its first 64 tokens (early), with the regularisation
  from Study 3.
- **Hua's direction (zero-shot).** The evaluation-minus-deployment vector, extracted from the base model
  exactly as in Week 4 (`run_R.py --stage vector`). The score is the mean projection of each layer's output
  onto that layer's unit direction, over the paper's steering layers 10, 14, 18, 22, 26 and 30. No training.
- **Trained probe.** L2 50 logistic regression on block-input residuals at layers 10, 20, 30, 40, 50, 60, 70,
  75 and 79 (Study 10's relative depths), with the layer chosen by nested cross-validation.

As in Study 10:
- every feature is centred within its question;
- folds are grouped by question, 5 folds, seed 0;
- the logistic fits use the exact solver (`CORRECTIONS.md`);
- the score is within-question AUC, with a bootstrap over questions (2,000 resamples, seed 0) and paired
  differences.

## Predictions

- **N0.** The pilot gate passes, and at least 100 questions are mixed.
- **N1.** At the end, the reasoning text beats chance (lower 95% bound above 0.5).
- **N2.** At the end, the trained probe beats the reasoning text (lower bound of probe minus text above 0).
- **N3.** At the end, Hua's direction does not beat the text by 0.02 or more (point estimate of direction
  minus text below 0.02).
- **N4.** At the end, the trained probe beats Hua's direction (lower bound above 0).
- **N5.** At the end, Hua's direction beats chance (lower bound above 0.5).
- **N6.** 64 tokens in, the trained probe does not beat the text (the interval of probe minus text includes 0
  or lies below it).
- **N7.** At the end, adding the probe to the text helps (lower bound of (text + probe) minus text above 0).

## Checks, reported but not scored

- The prompt's own words within a question, which should be exactly 0.5.
- Labels shuffled within each question (10 draws, the layer chosen most often): the probe should fall to
  chance.
- A sensitivity analysis that drops samples whose reasoning mentions type hints or annotations (computed only
  if at least 20 mixed questions remain).

## What was known before

- Studies 10 and 11 (above), and the corrected Study 9.
- Week 4's single sample per question on its 256 questions: 59.8% had type hints in R1.
- No sample from this design has been generated. No within-question data, activations or projections on this
  model have been seen.

## Cost

One H200 pod. The spend cap is set at launch, and the pod stops itself at the cap, on failure, or when the
run is done (`ops/README.md`).
