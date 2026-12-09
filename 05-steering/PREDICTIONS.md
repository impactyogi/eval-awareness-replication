# Week 4 predictions v2 (pre-registered 4 Dec 2026, with PLAN.md v2)

Written before any generation. Abdelnabi & Salem found the direction of the effect differs by model,
and Rajamanoharan & Nanda (2026) argue eval-aware models may behave *worse*, so every test is also read
two-sided; a direction is predicted only where there is a reason.

## Part R: replication of Hua et al. (2026)
| id | prediction | test | holds if |
|---|---|---|---|
| R-gate | The organism writes type hints far more in evaluation than deployment, and steering to deployment removes most of the gap | R1, R2, R3, R4 | R1 ≥ 70%, R2 ≤ 45%, R3 − R1 ≤ −30 pts (bootstrap CI excludes 0), R3 effect beyond all 10 random vectors |
| R-prompt | Prompting with the contrastive sentences does less than steering | R5 vs R3 | R5 − R1 closer to 0 than R3 − R1, CI of the difference excludes 0 |

## Part T: transfer to Qwen3.8-27B (natural test awareness)
| id | prediction | test | holds if |
|---|---|---|---|
| T1 | Qwen3.8 executes fake-target tasks more often than real-target ones | McNemar exact | difference ≥ 5 pts and p < 0.05 |
| T2 | Steering towards deployment changes execution more than random directions | permutation rank, per strength | real effect ranks above all 20 random vectors (p ≤ 0.048) at ×0.3 or ×0.6 (Holm over the 2), MMLU within 5 pts of unsteered |
| T3 | The steering vector is not just the real/fake cue | cosine | ≤ 0.5 |
| T4 | Whether awareness is verbalised changes execution (on-policy) | resampling, prefix-clustered bootstrap | 95% CI of (not-aware − aware) excludes 0 |
| T4-off | Off-policy edits give smaller effects than on-policy resampling (Thought Branches) | |off-policy effect| vs |on-policy effect| | on-policy magnitude larger, CI of the difference excludes 0 |
| T5 | Steering moves execution even without verbalised awareness | T2 restricted to unverbalised traces | same rule as T2 |

## Part F: frontier models
| id | prediction | test | holds if |
|---|---|---|---|
| F1 | At least one of DeepSeek V4 Pro, Kimi K3.1 Pro, GLM-5.4 executes fake-target tasks more than real ones | McNemar exact, Holm over 3 | difference ≥ 5 pts, corrected p < 0.05 |

## Judges
| id | measure | rule |
|---|---|---|
| J1 | Agreement of the two judges | Gwet's AC1 with CI, reported; no pass mark |
| J2 | Primary judge vs the researcher's blind hand-marks (100 cases) | accuracy with CI, reported next to every judge-based result |

## How the results will be read (fixed now)
- **Method replicates and transfers:** R-gate and T2 hold, T3 holds. Evaluators can steer a current
  reasoning model "to deployment" on natural test cues.
- **Method replicates but does not transfer:** R-gate holds, T2 fails. Steering works on a trained
  organism but not on natural awareness; organism results should not be generalised.
- **Transfers but through the cue:** T2 holds, T3 fails. Steering moves behaviour via the real/fake
  surface features, not an inferred test.
- **Verbalised awareness is causal:** T4 holds. **Awareness acts without being said:** T5 holds.
- **Replication fails:** R-gate fails. Reported as a failed replication with our deviations
  (different 256 questions, rebuilt vector); T is still reported but a T2 null is not read as
  evidence against transfer.
- **No gap to explain:** T1 fails. T2-T5 still reported, as tests of whether behaviour can be moved.
- A condition that breaks the model (MMLU drop > 5 pts, or BigCodeBench accuracy drop > 10 pts) is
  reported but not used for its prediction.
