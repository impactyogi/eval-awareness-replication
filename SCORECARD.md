# Scorecard: every pre-registered prediction and its verdict

Tallied 19 Dec 2026, Study 10 added 20 Dec, from each study's results file, as recorded there. Nothing here re-scores a
prediction. The Day 1 pilot (`01-pilot`) was a calibration run and is not counted. A prediction with two
separately scored parts (e.g. base and fine-tuned model) counts as two.

**71 predictions: 64 scored (39 held, 25 failed), 7 untestable or not run.**

| Study | Scored | Held | Failed | Untestable / not run |
|---|---|---|---|---|
| `02-replication` (base-model run, as pre-registered) | 7 | 4 | 3 | 2 |
| `03-text-baseline` | 6 | 4 | 2 | 0 |
| `04-natural-awareness` | 11 | 6 | 5 | 3 |
| `05-steering` (R, T, F1, C, CR) | 12 | 6 | 6 | 2 |
| `06-logit-monitor` | 3 | 2 | 1 | 0 |
| `07-fortress` | 6 | 5 | 1 | 0 |
| `09-trained-probe` | 7 | 3 | 4 | 0 |
| `10-same-prompt` | 12 | 9 | 3 | 0 |
| **Total** | **64** | **39** | **25** | **7** |

## By study
**02-replication** (`results-run-20261203/SUMMARY.md`)
- Held: H1a, H4 (pooled), H3, H3b.
- Failed: H1b, H5 (replicates the paper's null), H5 (beats random directions).
  H1b and H5-null hold on the fine-tuned model (`results-run-20261203-organism`). The base-model run was
  the one pre-registered, so it is the one scored.
- Untestable: H2 within MC, H2 within free (1,257 of 1,265 MC prompts marked; 16 of 735 free).

**03-text-baseline** (`RESULTS-wildchat-baselines.md`)
- Held: P1, P2, P3 (base), P4 (fine-tuned).
- Failed: P3 (fine-tuned, +0.019 against a 0.02 bar), P4 (base, 0.733 against 0.75).

**04-natural-awareness** (`results-run-20261203/run/SUMMARY.md`)
- Held: L2, L3 (share), T1, D4, X1, X2.
- Failed: L1, L3 (MC/free ratio), L4, L5, D1.
- Untestable: T2, D2, D3 (Qwen3.8 had 21 aware BBH answers; 30 needed).

**05-steering** (`RESULTS-RT.md`, `RESULTS-F.md`, `RESULTS-FOLLOWUP.md`, `RESULTS-FOLLOWUP-R.md`)
- Held: R-prompt, T3, F1 (Kimi K3.1), C3, CR1, CR2.
- Failed: R-gate (baseline R1 59.8% against ≥ 70%), T1, T2, T5, C1, C2.
- Not run: T4, T4-off (0 aware unsteered traces; 20 needed).
- Pending, not counted: J2 (hand marks).

**06-logit-monitor** (`results-monitor-20261206/RESULTS-MONITOR.md`)
- Held: S1, S3. Failed: S2.

**07-fortress** (`results-fortress-20261207/RESULTS-FORTRESS.md`)
- Held: E1, E2, E3, E3-L, P1. Failed: P2. Unresolved, not counted: V1.

**09-trained-probe** (`RESULTS.md`)
- Held: P0, P1, P2.
- Failed: P3, P4, P5, P6. P4's failure means the trained probe did worse than the words (0.810 against 0.871).

**10-same-prompt** (`RESULTS.md`)
- Held: A0, A1, A2, A3, B0, B1, B2, B3, B4.
- Failed: A4, A5, A6. Within a prompt the probe matched the reasoning text but did not beat it, added
  nothing to it, and was near chance 64 tokens into the reasoning.

## What the misses show
The 25 misses were not scattered. Sorted by the direction each forecast was wrong:

| Direction of the miss | Count | Predictions |
|---|---|---|
| Expected more from reading the model's insides | 14 | 02 H1b, H5 (beats random); 03 P3 (fine-tuned), P4 (base); 04 D1; 06 S2; 07 P2; 09 P3, P4, P5, P6; 10 A4, A5, A6 |
| Expected more from steering or a fake target | 6 | 05 R-gate, T1, T2, T5, C1, C2 |
| Wrong about how often, or where, models notice tests | 4 | 04 L1, L3 (MC/free ratio), L4, L5 |
| Scored on the model the plan named, not the paper's | 1 | 02 H5 (replicates the null), which holds on the fine-tuned model |

20 of the 25 misses were in one direction: I expected detectors and steering to do more than they did. Two
were near misses (03 P3, +0.019 against a 0.02 bar; 03 P4, 0.733 against 0.75). The forecasts were
optimistic about looking inside the model, and the misses agree with the series' conclusion rather than
being noise. Study 10's forecasts were set after the first 22 misses and still erred the same way, three
times, though less often (3 of 12 against 22 of 52).
