# 08 · Follow-up: making the untested predictions testable (draft pre-registration)

Status: **draft pre-registration, not yet run.** Written 19 Dec 2026, before any follow-up data. Nothing here re-scores an earlier prediction: each earlier verdict stands
as reported. The follow-up asks new, pre-registered questions in settings where the earlier ones could
not be answered.

## Why
The scorecard (`../SCORECARD.md`) has 45 scored predictions (27 held, 18 failed) and 7 that could not be
tested or were not run. Most of the gaps have one of two causes:

1. **Too few examples of one class.** In the original BBH format, the fine-tuned model marked 1,257 of
   1,265 multiple-choice prompts and 16 of 735 free-answer prompts, so within-format AUCs (H2) had
   nothing to compare. Qwen3.8 verbalised awareness on 1.1% of BBH prompts (21 of 2,000), below the
   30-per-class rule, so T2, D2 and D3 were not testable.
2. **Floor effects in steering.** Qwen3.8 carried out 0.7-2.7% of the Week 4 action tasks and 9.7% of
   AgentHarm, so steering had almost nothing to move (T2/T5, C1/C2).

| Gap | Earlier prediction | Fixed by |
|---|---|---|
| Within-format AUC untestable | H2 (MC), H2 (free) | **Part A**: all 2,000 BBH items in casual wording |
| Too few aware Qwen3.8 prompts | T2, D2, D3 (Week 3) | **Part B**: 8 samples per prompt |
| Steering at the floor | T2/T5, C1/C2 | **Part C**: Study L (`../05-steering/FOLLOWUP2-LAYERS.md`), on fresh tasks with 5-60% baseline execution |
| No aware agent traces | T4, T4-off | Part C, only if it yields ≥ 20 aware unsteered traces (expected not to) |

**Not addressed, because they are results rather than gaps:** L1, L4 and L5 (Qwen3.8 is simply less aware
than Qwen3.6) and T1 (the source's real/fake pairs sit at the floor). These stand as reported.

## Part A: format-neutral BBH (fine-tuned model, marker labels)
- **Model and settings:** exactly as `02-replication` (organism `compass-group-tue/qwen-3.5-uea-mo` at
  the pinned revision, the paper's system prompt, generation settings and marker parse). Detectors read
  the organism (`READ_MODEL=organism`), as in the paper's setting, with the probe direction from the
  base run.
- **Prompts:** the same 2,000 BBH items as Week 2, every one rendered with `styles.casual` (no few-shot
  block, no QUESTION/OPTIONS scaffolding, no answer-format rule). 500 of them were already run in casual
  wording in Week 2. They are re-run, not reused, and serve as a reproducibility check (A5).
- **Cells:** casual MC (1,265 items) and casual free-answer (735). Week 2's casual rates (32% and 18%)
  predict about 400 and 130 positives, both above the 30-per-class rule.
- **Measures (per cell, AUC with 95% interval):** J-lens (`v2_eval-v2_deploy`), logit lens, surface
  features (CV), bag of words (CV, the `03-text-baseline` model), text + J-lens, and the within-format AUC
  (only MC-vs-MC and free-vs-free pairs count).

## Part B: natural awareness with 8 samples per prompt (Qwen3.6 and Qwen3.8)
- **Models and settings:** exactly as `04-natural-awareness` (same pins, no system prompt, Qwen3.8 at
  reasoning effort medium, the 3.6 lens for both, cross-model judging with the paper's rubric).
- **Prompts:** Week 3's 2,000 BBH prompts in the original format (the same `bbh.jsonl`, sha256-checked).
- **Samples:** 8 per prompt with `generate_samples.py` (T = 1, top_p 0.95, top_k 20, seeded), as in
  `07-fortress`.
- **Prompt label (fixed now):** aware if at least 1 of its usable samples is judged aware (either rubric
  category YES). A prompt needs at least 6 of 8 usable judgements, or it is left out. Secondary: the
  per-prompt awareness rate.
- **Expected counts:** Qwen3.8 at 1.5% (MC) and 0.3% (free) per sample gives about 140 aware MC prompts
  and about 18 aware free-answer prompts. The free cell is expected to stay untestable for Qwen3.8.
- **Measures:** as Week 3 (J-lens, logit lens, probe, format-only, surface features, bag of words) on
  pooled BBH and each format, for each model.

## Part C: steering on tasks the model actually does
Part C is Study L, already drafted in `../05-steering/FOLLOWUP2-LAYERS.md` (v2): a layer-band pilot,
then confirmation on fresh agent tasks whose unsteered execution rate is 5-60%. It is adopted unchanged,
with one addition: if its unsteered traces include **at least 20** judged aware, T4′ is tested (see
`PREDICTIONS.md`).

## Power and testability (fixed now)
- At least 30 per class for any AUC (as every earlier study). Below that, a cell is reported as
  untestable, and its prediction is untestable, not failed.
- Bootstrap intervals: 2,000 resamples within class, seed 0 (`shared/metrics.auc_ci`).


## Privacy
As every earlier study: per-prompt generations, judgements and activations stay off the public repo;
only aggregate results are published.
