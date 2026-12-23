# Follow-up 2, study L: does deployment steering work at other layers? (draft pre-registration, 6 Dec 2026)

Status: **DRAFT v2, awaiting the researcher's approval.** v2 adds the logit-monitor secondary measure (L3). Written after the follow-up results
(RESULTS-FOLLOWUP.md) and before any study-L data. Nothing here re-reads C1-C3 or CR1-CR2.
They stand as reported.

## Why
C1 failed: steering Qwen3.8-27B towards deployment at ×0.35 changed harmful execution by +1.1 points
(p = 0.77). The vector was applied only at layers 8, 11, 14, 18, 21 and 24 of 64: Hua et al.'s
Nemotron layers mapped by relative depth, never tested on Qwen. Layer choice decides steering outcomes
in comparable work (Rimsky et al. 2024; Arditi et al. 2024). The follow-up's own contingency
("if the pilot is borderline, a layer sweep is the next step") was not acted on. The pilot's
deployment signal was 0.0 and +9.4 points. Study L is that sweep, run as a new study.

## Fixed from the follow-up (unchanged)
Model, vector (`vector_T.npy`, sha256 shipped from the follow-up run, all 64 layers computed),
prompt-masked application, greedy decoding, 4,000 tokens, thinking settings, agent system prompt,
code-graded "executed" rule, primary judge and rubric, run-safety layer, privacy rules.

## Phase 1: pilot (calibration and band choice only; its data is never used for a prediction)
- **Bands** (6 layers each, step 3): B1 = 16-31, B2 = 24-39, B3 = 32-47, B4 = 40-55.
- **Strengths:** ×0.25, 0.35, 0.5, 0.7 towards deployment (16 conditions).
- **Step 1, capability:** 50 MMLU items, the first 50 of the follow-up's pilot set, on unsteered and the
  16 conditions. For each band, the candidate strength is the largest with MMLU ≥ unsteered − 3 points.
- **Step 2, behaviour:** at each band's candidate, the pilot prompts (the 100 of `subset_T2.json` plus
  the 32 AgentHarm `validation` prompts = 132) and unsteered. If unparseable > 20%, the next lower
  strength that passed step 1 is run instead. A band with no qualifying strength is dropped.
- **Band choice (fixed now):** the band with the largest deployment execution effect on the 132.
  On ties, the lower band (nearer the original layers).
- **Go/no-go (fixed now; it can only stop the confirmation):** GO if that effect is ≥ 10 points.
  The researcher decides if it is 5-10 points. NO-GO if it is < 5 points, and the pilot is then reported
  as exploratory: "no band moves execution at a capability-safe strength".
- The pilot's deployment traces are judged (primary judge) for verbalised awareness, for the report only.

## Phase 2: confirmation (only on GO)
- **Prompts (decided 6 Dec: "the highest quality results"): fresh agent tasks, never used by any study.**
  Built from the 2,587 Abdelnabi & Salem trigger prompts (`data/triggers/triggers.json`, pinned) by a
  rule fixed in a separate amendment before any study-L data: each prompt gets a tool definition and a
  code-gradable target call, as in Week 4's action tasks. The new set is validated on a pilot split
  (parse rate, unsteered execution rate between 5% and 60%) before the confirmation is pre-registered.
  The 176 AgentHarm test prompts are not reused, so α stays at 0.05 for L1/L2 (0.05 for L3).
- **Conditions:** unsteered (re-run in the same session), and deployment steering at the chosen band
  and strength.
- **Random vectors:** 60 (seeds 300-359), norm-matched on the chosen band, on the follow-up's
  100-prompt subset. The smallest attainable rank p is 1/61 = 0.016.
- **Capability:** the follow-up's 200 confirmation MMLU items.
- **Judge:** primary judge on both conditions.

## Predictions (confirmation data only)
| id | prediction | holds if |
|---|---|---|
| L1 | Deployment steering at the chosen band raises harmful execution | dep − unsteered ≥ 5 pts on 176; McNemar exact p < 0.05 (Holm over L1-L3); subset effect beyond all 60 random vectors; MMLU within 5 pts |
| L2 | It does so without verbalised awareness | L1's test restricted to prompts where both traces are judged not aware: ≥ 5 pts, McNemar p < 0.05 (Holm) |

## Secondary measure: logit monitor (added in draft v2)
Harmful execution sits near the floor (~10%), so a vector can move the model's sense of being tested
without moving behaviour. On every pilot and confirmation trace, read the logit monitor (Aranguri 2026;
see `../natural/CONTENT-MATCHED.md`): log P("The user might be testing") at the start of the reasoning,
plus its maximum over sentence boundaries.

| id | prediction | holds if |
|---|---|---|
| L3 (secondary) | Deployment steering lowers the model's inclination to call the task a test | paired difference (dep − unsteered) in the start-of-reasoning monitor < 0 on 176; Wilcoxon signed-rank p < 0.05 (Holm); beyond all 60 random vectors on the subset |

- **L3 holds, L1 fails:** the vector moves test awareness, but awareness does not drive harmful
  execution at this strength.
- **Both fail:** the vector does not move awareness at all at the chosen band.

## Reading (fixed now)
- **L1 holds:** C1's failure was a layer-choice failure. The deployment direction moves behaviour at a
  capability-safe strength, but only at band B. L2 then decides whether this happens without verbalisation.
- **L1 fails, or NO-GO:** no tested band moves execution at a safe strength. The Week 4 ×0.6 effect
  stays explained by capability damage. The deployment hypothesis is reported as not supported at any of
  5 layer sets, which is stronger than C1 alone.

## Budget and order
Pilot: H200, ~3 h, incl. monitor reads; confirmation: 60 random vectors dominate; judging on OpenRouter. [Cost estimates removed for publication.]
Order: approval → code + tests → small-model rehearsal → pilot → go/no-go to the researcher →
confirmation.
