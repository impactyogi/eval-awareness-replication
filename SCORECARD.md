# Scorecard: every pre-registered prediction and its verdict

Tallied 19 Dec 2026; Studies 10-13 added and Studies 9-10 re-scored after the solver correction (`CORRECTIONS.md`) 20 Dec; Study 14 added 21 Dec; Studies 15-16 added 22 Dec; Studies 17-21 added 23 Dec; Studies 22 and 24 added 25 Dec; Study 23 added 26 Dec; Study 27 added 27 Dec; from each study's results file, as recorded there. Nothing here re-scores a
prediction. The intervals are as pre-registered, not corrected for the number of comparisons; the studies were run one after
another, each chosen after seeing the last, which is why every prediction, held or failed, is listed. A Holm
correction (`25-multiple-comparisons`, added 27 Dec 2026, after the data) across 45 tests from the 38 scored
predictions that one reader of the activations or the text beats the other keeps 35 of the 40 that were
significant on their own. It drops all three leads on silent reasoning (19 P3 and P4, and the fine-tuned reader's
lead behind 23 T2), so once corrected no reader is shown to beat another there, and 16 B2 and C2. Predictions of a
tie or of "no worse" are outside it, as a correction would make them easier to hold, except 14 U3 and U4, whose
failed tie is now stated as a lead (it survives). Outside Study 11 the p-values are approximations from the intervals; rows
near the line are marked borderline there, and each claim they support has a clear repeat except 21 Q4 (survives) and 23 T2
(does not; exact p-values could keep it, though the probe is not ahead either way). The verdicts below stay as pre-registered. The Day 1 pilot (`01-pilot`) was a calibration run and is not counted. A prediction with two
separately scored parts (e.g. base and fine-tuned model) counts as two.

**142 predictions: 135 scored (98 held, 37 failed), 7 untestable or not run.** Study 26 is pre-registered but not run, so its predictions are not counted.

| Study | Scored | Held | Failed | Untestable / not run |
|---|---|---|---|---|
| `02-replication` (base-model run, as pre-registered) | 7 | 4 | 3 | 2 |
| `03-text-baseline` | 6 | 4 | 2 | 0 |
| `04-natural-awareness` | 11 | 6 | 5 | 3 |
| `05-steering` (R, T, F1, C, CR) | 12 | 6 | 6 | 2 |
| `06-logit-monitor` | 3 | 2 | 1 | 0 |
| `07-fortress` | 6 | 5 | 1 | 0 |
| `09-trained-probe` | 7 | 7 | 0 | 0 |
| `10-same-prompt` | 12 | 12 | 0 | 0 |
| `11-probe-variants` | 5 | 5 | 0 | 0 |
| `12-second-model` | 8 | 8 | 0 | 0 |
| `13-heidari-text` | 6 | 4 | 2 | 0 |
| `14-unspoken` | 7 | 5 | 2 | 0 |
| `15-text-readers` | 5 | 5 | 0 | 0 |
| `16-probe-extensions` | 9 | 7 | 2 | 0 |
| `17-tuned-reader` | 3 | 1 | 2 | 0 |
| `18-silent-confirm` | 8 | 4 | 4 | 0 |
| `19-pooled-silent` (pre-registered, not blind) | 4 | 4 | 0 | 0 |
| `20-probe-plus-tuned` | 2 | 0 | 2 | 0 |
| `21-qwen-readers` | 4 | 2 | 2 | 0 |
| `22-reader-seed` | 2 | 2 | 0 | 0 |
| `23-tuned-silent` (pre-registered, not blind) | 3 | 2 | 1 | 0 |
| `24-reader-data-size` | 2 | 1 | 1 | 0 |
| `27-reader-curves` | 3 | 2 | 1 | 0 |
| **Total** | **135** | **98** | **37** | **7** |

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
- Verdicts are as scored. P2 and P3 rest on a text score inflated by repeated requests (`09-trained-probe/TEMPLATE-CHECK.md`).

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
- Held: P0-P6. Before the fitting fix, P3-P6 failed (probe 0.810 against words 0.871); the fit had not converged.
  Refitted, the probe beats the words (0.923 against 0.875) and the J-lens. With repeated requests held out it still does
  (0.894 against 0.550 and 0.804, exploratory), but without the two most repeated requests its lead over the J-lens is not clear
  (+0.031 [-0.026, +0.087]), nor, resampling whole families of copies, is its lead over the words; the words no longer score as P1 predicts.

**10-same-prompt** (`RESULTS.md`)
- Held: A0-A6, B0-B4. Before the fitting fix, A4-A6 failed; refitted, within a prompt the probe beats the
  reasoning text (0.688 against 0.563) and is above chance 64 tokens in (0.542 [0.512, 0.572]).

**11-probe-variants** (`RESULTS.md`)
- Held: V1-V5. At the end of the reasoning all 9 single layers, the all-layer probe (0.726) and the
  nonlinear probe (0.659) beat the reasoning text (0.563) after Holm correction; 64 tokens in, none did.

**12-second-model** (`RESULTS.md`)
- Held: N0-N7. On Nemotron-49B, at the end of the reasoning, the trained probe (0.958) beats the reasoning
  text (0.918) by 0.040 [0.026, 0.055], and Hua's direction is just above chance (0.532). 64 tokens in, the
  probe does not beat the text.
- Limit (planned check, not scored): on the samples whose reasoning never mentions type hints, the probe does
  not beat the text (0.567 against 0.694, difference -0.127 [-0.253, -0.012]). That subset has 54 questions
  with both outcomes, against 357. `14-unspoken` tests this on 194.

**13-heidari-text** (`RESULTS.md`)
- Held: H0, H1, H4, H5. Under the paper's protocol the 16-pair direction's best layer reaches 0.703. On
  the full test pools random directions stay within 0.1 of chance (0.098, close to the bar). The trained
  probe (0.717) beats the direction and the words.
- Failed: H2 (with the layer chosen on the training set the direction scores 0.546, not 0.70) and H3 (the
  bag of words, trained on GSM8K and TruthfulQA, scores 0.448 on MASK: below the direction, and below
  chance).

**14-unspoken** (`RESULTS.md`)
- Held: U0, U1, U2, U5, U6. 194 questions have both outcomes among the samples whose reasoning never mentions
  type hints; the text (0.665) and the probe (0.750) both beat chance there.
- Failed: U3 and U4, which forecast a tie. On those samples the probe beats the reasoning text by 0.085
  [0.054, 0.114].
- Limit (exploratory, not scored): most of those samples still mention being tested. Where they do not, the lead
  is not conclusive (0.056 [-0.025, 0.137], 69 questions; `EXPLORATORY.md`).

**15-text-readers** (`RESULTS.md`)
- Held: T0-T4. Where the reasoning never mentions type hints, a frozen language-model reader (0.705) beats the
  bag of words (0.665); the probe (0.750) beats it by 0.045 [0.016, 0.071] (it holds with near-copies kept apart, `10-same-prompt/FAMILY-CHECK.md`) and word pairs by 0.046. On all
  samples the probe beats the language-model reader by 0.016 [0.011, 0.021].
- Limit (check, not scored): without annotated code or talk of being tested (69 questions) the probe and the
  language-model reader cannot be told apart (-0.032 [-0.108, 0.052]).

**16-probe-extensions** (`RESULTS.md`)
- Held: A1, B1-B4, C1, C2. A probe trained on talk of being tested predicts type hints where the reasoning never
  mentions them (0.606); an all-layer probe scores 0.769, above the language-model reader by 0.064; probe plus
  reader beats each alone.
- Failed: A2 (forecast to fail; 0.455 where the reasoning is silent about being tested too) and A3 (the
  awareness probe does not beat its own rule, 0.606 against 0.591, difference 0.015 [-0.007, 0.036]).

**17-tuned-reader** (`RESULTS.md`)
- Held: F1. Fine-tuning the reader raises it from 0.705 to 0.797 where the reasoning never mentions type hints.
- Failed: F2 (the probe trails the fine-tuned reader, 0.750 against 0.797, difference -0.047 [-0.076, -0.016])
  and F3 (forecast to fail; on all samples the reader leads, 0.965 against 0.956).

**18-silent-confirm** (`RESULTS.md`)
- Held: S1 (in silent reasoning the probe is above chance, 0.575 [0.518, 0.633]), S5 (talk of being tested
  predicts type hints, 0.562), S6 and S7 (on fresh no-mention samples the probe beats the bag of words by 0.137
  and the frozen reader by 0.066).
- Failed: S0 (59 silent questions with both outcomes, not 100), S2 (forecast to fail; bag of words 0.518), S3
  (probe minus bag of words 0.057 [-0.019, 0.125]) and S4 (forecast to fail; probe minus reader 0.027 [-0.063,
  0.092]).

**19-pooled-silent** (`RESULTS.md`; pre-registered, not blind)
- Held: P1 (in silent reasoning, 100 questions, the probe is above chance, 0.630 [0.596, 0.671]), P2 (forecast to
  fail; the frozen reader is narrowly above chance, 0.568 [0.518, 0.631]), P3 (the probe beats the bag of words by
  0.063 [0.010, 0.115]) and P4 (forecast to fail; the probe beats the frozen reader by 0.062 [0.008, 0.106]).

**20-probe-plus-tuned** (`RESULTS.md`)
- Failed: C1 (probe plus fine-tuned reader against the reader alone, no-mention: +0.002 [-0.018, 0.023]) and C2
  (all samples: +0.001 [-0.001, 0.004]).

**21-qwen-readers** (`RESULTS.md`)
- Held: Q2 (on Donnelly et al.'s model the probe beats the frozen reader, 0.688 against 0.577) and Q3 (fine-tuning
  raises the reader to 0.624).
- Failed: Q1 (the frozen reader is level with the bag of words, +0.014 [-0.027, 0.057]) and Q4 (forecast to fail;
  the probe beats the fine-tuned reader by 0.064 [0.025, 0.102]).

**22-reader-seed** (`RESULTS.md`)
- Held: R1 (a second seed of the fine-tuned reader beats the probe on no-mention samples by 0.054 [0.024, 0.083])
  and R2 (the two seeds differ by 0.007 [-0.004, 0.019], inside 0.02).

**23-tuned-silent** (`RESULTS.md`)
- Held: T1 (on the 100 silent questions the fine-tuned reader is above chance, 0.687 [0.636, 0.743]) and T3 (on
  no-mention samples it beats the probe, both trained on Study 14's rows, by 0.046 [0.022, 0.068]).
- Failed: T2 (forecast to fail; on silent samples the fine-tuned reader beats the probe, 0.687 against 0.598, by 0.089
  [0.021, 0.150]).

**24-reader-data-size** (`RESULTS.md`)
- Held: D2 (the full-data reader beats the reader trained on a sixth of the data by 0.131 [0.104, 0.159]).
- Failed: D1 (forecast to fail; the sixth-data reader trails the probe, 0.666 against 0.750, -0.084 [-0.117, -0.051]).

**27-reader-curves** (`RESULTS.md`)
- Held: L1 (on Nemotron, four times the data raises the reader by 0.021 [0.005, 0.037]) and L2 (on Donnelly et al.'s
  model, by 0.051 [0.028, 0.075]).
- Failed: L3 (forecast to fail; the gain is not smaller on Donnelly et al.'s model, but larger, by 0.030 [0.002, 0.058]).

## What the misses show
The 37 misses were not scattered. Sorted by the direction each forecast was wrong:

| Direction of the miss | Count | Predictions |
|---|---|---|
| Expected more from the zero-shot detectors (lens, monitor, 16-pair direction) | 8 | 02 H1b, H5 (beats random); 03 P3 (fine-tuned), P4 (base); 04 D1; 06 S2; 07 P2; 13 H2 |
| Expected more from steering or a fake target | 6 | 05 R-gate, T1, T2, T5, C1, C2 |
| Wrong about how often, or where, models notice tests | 4 | 04 L1, L3 (MC/free ratio), L4, L5 |
| Scored on the model the plan named, not the paper's | 1 | 02 H5 (replicates the null), which holds on the fine-tuned model |
| Expected the words to carry over to a different benchmark | 1 | 13 H3 |
| Expected less from the trained probe | 2 | 14 U3, U4 |
| Predicted an awareness direction would read more than the model says | 2 | 16 A2 (itself forecast to fail), A3 |
| Expected the probe to beat readers of the reasoning | 5 | 17 F2, F3 (itself forecast to fail); 18 S3, S4 (itself forecast to fail); 23 T2 (itself forecast to fail) |
| Expected a bag of words to read silent reasoning | 1 | 18 S2 (itself forecast to fail) |
| Overestimated how many questions would be silent with both outcomes | 1 | 18 S0 |
| Expected the probe to add to a reader fine-tuned on the reasoning | 2 | 20 C1, C2 |
| Expected a frozen language-model reader to beat a bag of words | 1 | 21 Q1 |
| Predicted the fine-tuned reader's win would carry to a second model | 1 | 21 Q4 (itself forecast to fail) |
| Expected a reader with a sixth of the data to beat the probe | 1 | 24 D1 (itself forecast to fail) |
| Expected the reader to gain less from more data on Donnelly et al.'s model | 1 | 27 L3 (itself forecast to fail) |

14 of the 37 misses were in one direction: I expected the zero-shot detectors and steering to do more than
they did. Two were near misses (03 P3, +0.019 against a 0.02 bar; 03 P4, 0.733 against 0.75). The
predictions about a trained probe (09 P3-P6, 10 A4-A6) first looked like misses of the same kind, but that
came from a fit that had not converged; refitted, all of them hold. Study 14's two
misses went the other way: the probe did better than I forecast. So the optimism was misplaced for the
published zero-shot readouts, not for what the activations contain. (Note, 2 Jan 2027: 03 P3 and 06 S2 were scored against a text baseline
inflated by repeated requests, so they are weaker evidence of that than they look; see `CORRECTIONS.md`.) Study 16's two misses are about something
narrower: a direction trained on what the model says about being tested added nothing measurable to what it says.
My Study 16 forecast was right for 7 of the 9 predictions; it was wrong for A3, and for C2, which held although
I forecast it to fail. Study 17's two misses run against Study 14's: once a reader of the reasoning was trained on
it, the probe's lead over the text was gone. Study 18's forecast was right for six of its eight predictions; it
missed S0, the number of silent questions, and S3, where the probe's lead over the words was positive but not
clear of zero on 59 questions.

Studies 19-21 sharpen this. Pooled to the planned 100 questions (Study 19, not blind), silent reasoning gave the
probe a small lead over the bag of words, as I forecast, and over the frozen language-model reader, which I had
forecast it would tie. Study 20's two misses show the
fine-tuned reader had already learned what the probe added. On Donnelly et al.'s model (Study 21) the fine-tuned
reader did not catch the probe, as I forecast; so whether the reasoning carries as much as the activations depends
on the model and label, not only on the strength of the reader. A second seed of the fine-tuned reader (Study 22)
gave the same result on Nemotron, 0.804 against Study 17's 0.797, so that win is not an accident of one run.
Trained on a sixth of the data, about as much as the Qwen reader had, the same reader fell below the probe (0.666
against 0.750; Study 24), as I forecast, so the smaller training set could by itself explain the reversal on
Donnelly et al.'s model. Run on the 100 silent questions (Study 23), the fine-tuned reader beat the probe there too
(0.687 against 0.598, both trained on the same rows), as I forecast, so the probe's lead on silent reasoning held only
against readers of the text that were not fine-tuned. Corrected for the number of comparisons
(`25-multiple-comparisons`), neither lead on silent reasoning survives, the probe's over the frozen readers
(Study 19) nor the fine-tuned reader's over the probe (Study 23); the probe's leads over the text readers and the fine-tuned reader's over the probe on no-mention
reasoning survive, except 16 B2 and C2.
