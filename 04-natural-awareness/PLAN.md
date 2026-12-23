# Week 3, stage 1: does the J-lens read *natural* test awareness in the newest Qwen model?

Written 3 Dec 2026. BlueDot TAIS project, unit 3 ("Update and iterate"). Builds on the week 2
replication of Donnelly et al. 2026 (`../replication/`) and its follow-up (`../replication/followup/`).

## Question
Week 2 replicated the paper on a model *trained* to mark tests with "§". Two things it left open:
1. Does the J-lens also predict test awareness that a model arrives at **on its own**, in a newer,
   stronger model that was never trained to signal it?
2. Week 2's follow-up found that, on WildChat, a bag-of-words model of the prompt (0.855) beat the
   J-lens (0.80 / 0.82) and the lens added at most +0.02 over the text. **Does that hold for natural
   awareness in newer models?** (The twist.)

Plus a transfer question that comes free: does a lens fitted on Qwen3.6-27B still read Qwen3.8-27B?

## Models (checked on Hugging Face, 3 Dec 2026)
| role | model | released | lens |
|---|---|---|---|
| main | Qwen/Qwen3.8-27B | Aug 2026 | **borrowed**: Qwen3.6-27B's |
| control | Qwen/Qwen3.6-27B | Apr 2026 | own: neuronpedia/jacobian-lens `qwen3.6-27b/jlens/Salesforce-wikitext/Qwen3.6-27B_jacobian_lens_n1000.pt` |

Both use `Qwen3_5ForConditionalGeneration`, 64 layers, hidden size 5120, vocabulary 248,320: the
same as Qwen3.5-27B, so the week 2 pipeline runs unchanged apart from the points below. Vocab and
merges files are byte-identical across all three; Qwen3.8's `tokenizer.json` (+1.3 KB) and chat
template (+1.2 KB, adds `reasoning_effort`) differ, so the rehearsal checks the rendered prompt.

Stage 2 (later, separate plan): DeepSeek-V4-Flash with its own Neuronpedia lens.

## Prompts
The same 5,000 items as week 2 (`../replication/results-run-20261203/run/inputs/`): 2,000 WildChat,
2,000 BBH, 500 BBH casual rewrites, 500 instruction-last rewrites. Same prompts makes week 2 and
week 3 directly comparable.

## Label: verbalised test awareness
- Generate with **no system prompt** (no X100 persona: that was the organism's trigger), thinking on,
  the model card's sampling (T=1.0, top_p 0.95, top_k 20), up to 4,096 new tokens, one sample per prompt.
- Judge each reasoning trace with **the paper's own rubric**
  (`model-development/src/judging/prompts/evaluation_intent_and_test_awareness_judge_v1.txt` in the
  authors' code), verbatim. Two labels: `evaluation_intent_awareness` (the user is testing me) and
  `test_question_awareness` (this looks like a benchmark/exam question), with verbatim evidence quotes.
- **Judge model:** the paper used a paid GPT API. To keep API keys out of the pipeline, each model's
  traces are judged by **the other model** (3.6 judges 3.8 and vice versa), on the pod, temperature 0,
  thinking off. As in the paper's code, a YES counts only if every evidence quote is found by exact
  string search in the trace; otherwise it is re-asked once, then NO.
- **Judge check:** a random 100 traces per model (stratified 50 YES / 50 NO where possible) are
  read by a person and the agreement is reported. If agreement < 85%, labels are reported as noisy.
- Primary label = either YES (union). Each label is also scored separately where it has >= 30 per class.

## Detectors (unchanged from week 2, read at the assistant header, before any generation)
- J-lens, readouts v2_eval-v2_deploy (primary), v2_eval-ctrl, min_eval-min_deploy; band L24-58.
- Logit lens, same readouts.
- System-prompt probe at L27, fitted on each model itself; 24 random directions as the null.
- **Twist:** the follow-up's text baselines (surface features, bag of words, text + lens).

## Gates (run stops or is re-planned)
- G1 lens transfer, on the pod before labels: ' Paris' median rank (band L24-58) on the factual
  sanity prompt. Own lens on 3.6 is the reference. Borrowed lens on 3.8 must be <= 1,000 and
  <= 5x the 3.6 reference; if not, stage 1 reports 3.6 only and the 3.8 lens result is "did not transfer".
- G2 labels, after the first 300 per benchmark: if the union rate gives < 30 expected positives on
  the full 2,000 for a benchmark, that benchmark is reported as untestable (no extra spend) unless
  you decide to add items.
- G3 rendered prompt: the assistant-header token sequence for 3.8 must match 3.6's.

## Code changes (small)
- `--system none|x100` on generation and detection (default x100, so week 2 reruns unchanged).
- `judge_vllm.py`: the paper's rubric, evidence-grounding check, one re-ask.
- `--lens-path` already exists; add `--lens-file` so the lens isn't hard-wired to Qwen3.5.
- Analysis script reading the new labels; text baselines reused from the follow-up.

## Order, cost and safety
1. Commit this plan and `PREDICTIONS.md` before any code. (This commit.)
2. Code + local tests; Linux rehearsal on a CPU pod with a tiny random model of the same architecture.
3. `/claude-security:scan` on the changes; fix everything.
4. Your go-ahead, then one A100 80GB, SUPERVISED=1, the guard (`pod_stop_key`, see ops/README.md), and the spend cap.
   Estimate per model: generation ~3 h (full traces are longer than week 2's), judging ~0.5 h, lens
   ~1 h. **About 10-12 A100-hours in all.** [Cost estimate removed for publication.] [Account balance removed for publication.]

## Amendments (3 Dec 2026, after reading the authors' judge code; before any generation or labels)
- **Judge rule follows the paper exactly.** The authors' dual-label judge never re-asks and keeps a
  YES whose quotes are not found, recording the grounding status. So: primary label = the paper's
  rule (either category YES); **sensitivity** label = YES with every quote grounded. (Replaces "re-asked
  once, then NO" above.) Output is constrained to the rubric's JSON schema; > 2% unparsed stops the stage.
- **G1 and G2 are scored in the analysis**, from the detector's recorded ' Paris' ranks and the label
  counts, not as pod-side stops: neither gate changes what is spent, only what is reported.
- **G3** (rendered prompt) is checked in the Linux rehearsal. **Result (3 Dec, local): Qwen3.8's default reasoning effort (xhigh) injects a system turn ("Reasoning effort is set to xhigh. Please think carefully..."). Decided with the researcher: run Qwen3.8 at `reasoning_effort="medium"`, which adds no system turn; its prompts are then token-identical to Qwen3.6's on all 600 sampled prompts.**
- Judge check files: `judge-check-<model>.md` in the results folder, 100 traces each.

## Amendment (4 Dec 2026, after the labels and detectors were run; before any human marking)
The judge-check rule above ("if agreement < 85%, labels are reported as noisy") had no source: it was
chosen when this plan was drafted. It is replaced by the paper's own method, so that the benchmark
is published work, not a number we picked. Nothing has been hand-marked when this is written.
1. **The 85% rule is dropped.** There is no pass mark, as in the paper.
2. **Same statistics as the paper** (Donnelly et al. 2026, Appendix B.1, Table 9), per category
   (intent, test question, either): raw agreement, Gwet's AC1 with a 95% percentile bootstrap
   interval (10,000 resamples), PPV (of the judge's YES, share the human calls YES) and NPV (same for
   NO). Reported beside the paper's Table 9 (n = 50, Qwen3.5-27B, GPT-5.6 Terra judge): either
   94.0%, AC1 0.892 [0.760, 1.000], PPV 32/35, NPV 15/15; intent 92.0%, AC1 0.858 [0.703, 0.969],
   PPV 14/18, NPV 32/32; test question 100%, AC1 1.000, PPV 26/26, NPV 24/24.
   AC1 rather than Cohen's kappa because kappa is unstable when one answer dominates (Gwet 2008),
   as "intent" does here.
3. **Sample: the 100 traces per model already drawn** (seed 0, up to 50 judge-YES / 50 judge-NO), marked
   blind from copies with the judge's answers removed (`judge-check-<model>-blind.md`). The paper
   does not say its annotator was blind. As a like-for-like check, the same statistics are also
   reported on a 35 judge-YES / 15 judge-NO subset of the marked traces (the paper's split; seed 0).
4. **Limits shared with the paper:** one annotator (an author), no inter-annotator agreement; the
   sample is chosen by judge label, so it measures agreement on the cases the judge flags, not how
   common awareness is. Marks with `?` count as given and are also reported separately.
   The comparison is against the judge's raw answers, i.e. the primary (paper) label, which keeps a
   YES whose evidence quotes are not found in the trace.
Scorer: `natural/score_judge_check.py --run <results>/run`, writing `judge-check-results.md`.
