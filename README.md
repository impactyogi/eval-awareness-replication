# Replicating Donnelly et al. (2026): can a lens read unverbalised test awareness?

Code and result summaries for an independent replication of Donnelly, Chapple, Puerto and Abdelnabi (2026), *A Model Organism for Studying Unverbalized Evaluation Awareness* ([arXiv 2611.09945](https://arxiv.org/abs/2611.09945)), written up in a six-part series (Parts 1–2 set out the question and the choice of study; Parts 3–6 use this code):

- **Part 1, the question:** [Why Reading Their Reasoning Isn't Enough](https://computationalcontemplation.substack.com/p/do-ai-models-know-when-theyre-being).
- **Part 2, the study:** [The Study I Chose to Replicate, and Why](https://computationalcontemplation.substack.com/p/do-ai-models-know-when-theyre-being-eb4).
- **Part 3, the pilot:** [Multiple-Choice Formatting Gives the Test Away](https://computationalcontemplation.substack.com/p/do-ai-models-know-when-theyre-being-2c8). Code: `01-pilot/`.
- **Part 4, the full run:** [The Paper Replicates, but the Signal Was There Before Training](https://computationalcontemplation.substack.com/p/do-ai-models-know-when-theyre-being-ba7). The paper's sample sizes and lens, read on both the fine-tuned and the base model. Code: `02-replication/`.
- **Part 5, the side studies:** [Steering Changed Behaviour, but the Detectors Still Followed the Prompt](https://computationalcontemplation.substack.com/p/do-ai-models-know-when-theyre-being-a3f). Natural test awareness in two Qwen models, steering, a logit monitor and the hand check of the judge. Code: `04-natural-awareness/` to `07-fortress/`.
- **Part 6, what survives a text baseline:** [A Probe Reads More Than the Prompt, but on Nemotron No More Than the Reasoning](https://computationalcontemplation.substack.com/p/does-the-lens-see-awareness-or-just). The trained probe against stronger readers of the text, and what the series adds up to. Code: `09-trained-probe/` to `27-reader-curves/`.

The paper fine-tunes Qwen3.5-27B to write a hidden marker, §, when it recognises it is being tested, and asks whether detectors built on the base model can see that recognition in the fine-tuned model's internal state. The main detector is the Jacobian lens (J-lens).

## In brief

- **Question.** When a detector reads a model's internal state and says the model thinks it is being tested, is it reading more than the text already shows?
- **Why it matters for AI safety.** A model that can tell it is being tested may behave differently in the test than in use, so a safety evaluation can mislead. Detectors of test awareness are meant to catch that, but only if they add something to reading the text.
- **What I found.** The paper's numbers replicate, but a simple reader of the prompt did as well as the published detectors. A probe trained on the activations read more than the prompt and more than simple readers of the model's reasoning, on two model families. On Nemotron, a language model fine-tuned on that reasoning beat the probe (0.797 against 0.750), though its lead over the strongest probe tried is smaller and borderline (0.797 against 0.769, exploratory). On Donnelly et al.'s model the probe stayed ahead of the same kind of reader (0.688 against 0.624), but that reader had about a sixth as much data, so this is not settled.
- **What I added.** Each replication came with a twist: reading Donnelly et al.'s model before its marker training; comparing harmful and harmless versions of the same request with Aranguri's monitor; choosing Heidari et al.'s layer without the test data; and, the main one, answering the same prompt many times and comparing a probe with stronger and stronger readers of the model's reasoning.
- **What it does not show.** Nothing here shows a model knowing it is being tested in a way its text does not reveal. On Nemotron the label is whether the answer has type hints, so the probe may be reading a plan to write them rather than a belief about being tested.
- **Models.** Eight, from five families. The main result rests on two, both specially trained: Donnelly et al.'s Qwen3.5-27B and Hua et al.'s Nemotron-49B. The side studies use Qwen3.6-27B, Qwen3.8-27B and three frontier models (Kimi K3.1 Pro, DeepSeek V4 Pro and GLM-5.4), and Study 13 uses Qwen3-8B. The frontier models were tested on behaviour only, through an online service that returns text, not activations, so no probe could be run on them.
- **What to do with it.** Before trusting a detector's score, compare it with the strongest reader of the text you can build. [`baseline-check/`](baseline-check/README.md) runs a first version of that comparison on your own data.
- **Next.** One comparison on silent reasoning, fixed in advance and scored blind ([`26-blind-silent/`](26-blind-silent/)), is written and tested but not run.

Short on time? Read this section, then the [research path](#research-path) and [Part 6](https://computationalcontemplation.substack.com/p/does-the-lens-see-awareness-or-just).

## Results

5,000 prompts: 2,000 from WildChat, 2,000 from BBH, and 1,000 BBH rewrites (500 in everyday words, 500 with the format instruction moved to the end). One A100 80GB. AUC with a Hanley–McNeil 95% interval.

| | Paper | Fine-tuned model (as the paper) | Base model, before fine-tuning |
|---|---|---|---|
| J-lens, WildChat | 0.821 | 0.823 [0.793, 0.853] | 0.802 [0.771, 0.833] |
| J-lens, BBH | 0.777 | 0.772 [0.752, 0.792] | 0.466 [0.440, 0.493] |
| Marker rate, WildChat | 14.8% | 15.0% (301 of 2,000) | |
| Marker rate, BBH | 63.4% | 63.6% (1,273 of 2,000) | |

- All 8 of the paper's detector numbers checked (three lens variants and the linear probe, on both benchmarks) fall inside our intervals on the fine-tuned model.
- On BBH the marker follows question format: 99.4% of multiple-choice questions are marked and 2.2% of free-answer ones. Format alone predicts it at AUC 0.988, and a surface-features model at 0.990.
- Rewriting BBH questions in everyday words cuts the marker rate by 38 points.

Full tables are in `02-replication/results-run-20261203-organism/SUMMARY.md` (fine-tuned model), `02-replication/results-run-20261203/SUMMARY.md` (base model) and `02-replication/results-run-20261201/LABELS-SUMMARY.md` (labels). The pilot's results are in `01-pilot/results/` and its diagnosis in `01-pilot/ROOT-CAUSES.md`. Each study folder's README gives its headline numbers and where they come from.

## How the project was run

The sprint ran in weekly stages, each reviewed before the next. The project was not one replication: each stage asked the next question the last one raised.

- **The question (Part 1)** named Heidari et al. (2026) as a starting point.
- **The study (Part 2)**, after talking with my facilitator, chose Donnelly et al. (2026) instead: their fine-tuned model writes a marker, so a detector can be scored against a label. It planned one extension, a test of whether the detectors read the question format.
- **The pilot, the replication and its follow-up (Studies 01-03, through Week 2)** found the format confound, replicated the paper, and found that the prompt's words alone matched the detectors. That raised the question the rest of the project follows: does a detector read test awareness beyond what the text already shows?
- **Weeks 3 and 4 (Studies 04-07)** tried other published methods: natural awareness, steering, a logit monitor and Aranguri's own setup. The three detector studies among them (04, 06, 07) also reported the prompt's text beside the detector.
- **Studies 09-27, except 13 and 26 (pre-registered, not run),** test the question in depth, each study chosen after the last. With Studies 01-03 they form the main thread in the table below.
- **Study 13** finished the Heidari et al. replication named in Part 1.

## Research path

The studies were run one after another, each chosen after seeing the last. This is the order, with the question each asked and why it followed. The main thread narrows one question: does a detector read test awareness beyond what the text already shows?

**Main thread**

| Study | Question, and why it followed | Outcome |
|---|---|---|
| `01` | Does the lens read the test, or the question format? | On BBH, format alone predicted the marker almost perfectly, so the full run needed a format control |
| `02` | Do the paper's numbers hold, and does the base model read the same signal? | All 8 replicate; the base model reads WildChat almost as well (0.802), so the signal may come from the prompt |
| `03` | Can the prompt's words alone match the detectors? | Yes: the best detector added at most +0.019 |
| `09` | Does a probe trained on the activations beat the words? | Yes, +0.048, but the prompts differ, so the prompt is not ruled out |
| `10` | With the prompt held fixed, does the probe beat a reading of the model's own reasoning? | Yes, +0.125 at the end of the reasoning; 64 tokens in, no |
| `11` | Is that one lucky layer? | No: every stored layer beats the text; all layers together +0.163 |
| `12` | Does it hold on a second model family, Nemotron? | Yes, +0.040; where the reasoning never mentions type hints (54 questions) the probe trailed, −0.127, in a planned check, so Study 14 retested it |
| `14` | Settle that no-mention case with more samples | The probe leads the words by +0.085 (194 questions) |
| `15` | Against stronger readers of the text? | A frozen language-model reader halves the lead, to +0.045 |
| `16` | Does the probe read talk of being tested, and do more layers help? | A probe trained on that talk predicts no better than the talk; all layers lead the frozen reader by +0.064 |
| `17` | Against a reader fine-tuned on the reasoning? | It beats the probe, by 0.047 |
| `18` | Do Studies 14-15 hold on fresh samples, with the rules fixed first? | Yes on no-mention reasoning; on silent reasoning (59 questions) nothing clearly ahead |
| `19` | Pooled to the planned 100 silent questions? | The probe leads the frozen readers by about 0.06 (not blind; does not survive the correction) |
| `20` | Does the probe add anything to the fine-tuned reader? | No, +0.002 |
| `21` | Does the fine-tuned reader win on Donnelly et al.'s model too? | No: the probe leads by 0.064, with the reader trained on a sixth as much data |
| `22` | Was Study 17 one lucky seed? | No: a second seed beats the probe by 0.054 |
| `23` | Does the fine-tuned reader match the probe on silent reasoning too? | It leads by 0.089 (not blind; borderline, does not survive the correction) |
| `24` | Could the smaller training set explain Study 21? | Yes: on Nemotron a reader trained on a sixth also falls behind the probe, by 0.084 |
| `25` | Which results survive correction for the number of comparisons? | 35 of the 40 significant on their own, across 45 tests from 38 predictions; on silent reasoning no reader is shown to beat another |
| `26` | One comparison on silent reasoning, fixed in advance and scored blind? | Pre-registered, with its code written and tested; not run, ready when compute is available |
| `27` | Does the reader gain as much from more data on Donnelly et al.'s model as on Nemotron, at matched sizes? | More: +0.051 against +0.021 for four times the data, a difference of 0.030 [0.002, 0.058], so the smaller training set is the likelier reason for Study 21; not settled without more answers |

**Side studies** (the Week 3 and 4 stages, Studies 04-07, and the draft 08; outside the main claim). Studies 04-07 each tested a published method on its own terms; none is part of the evidence for the main result.

- `04` Does the lens read test awareness in models never trained to signal it? No: 0.439 and 0.541 on two Qwen models, against 0.690 and 0.966 for the prompt's text.
- `05` Does steering along a test-awareness direction change behaviour? Yes on Hua et al.'s model (−46.9 points); no usable effect on Qwen3.8, the one other model steered, and none on its AgentHarm follow-up (+1.1 points [−2.8, 5.1]).
- `06` Does a cheaper detector, Aranguri's logit monitor, do better? It beat the lens, but beside the prompt's text it added nothing on Qwen3.6 (−0.056 [−0.131, 0.016]) and very little on Qwen3.8 (+0.007 [0.001, 0.013]), so the pre-registered prediction failed.
- `07` Does the monitor hold on Aranguri's own setup, and does the AI judge agree with hand labels? The monitor holds, the text does better, and the judge agreed on 71 of 77 in the blind first pass and 75 of 77 after a second look that was not blind.
- `08` A draft follow-up on the untestable predictions, not run.

**Part 1's plan, finished** (`13`, outside the main claim). The Heidari et al. replication named in Part 1: their direction reaches 0.703 under the paper's protocol, but 0.546 with the layer chosen on training data, and a trained probe reaches 0.717. Its label is whether a prompt comes from a benchmark, not test awareness, and its bag of words did worse than chance on a test pool unlike its training set (0.448), so it is outside the main claim and the correction.

**What the main thread adds up to**

- The published zero-shot detectors did not beat a reader of the prompt.
- A trained probe reads more than the prompt and more than simple readers of the reasoning, on both models. These results survive correction for the number of comparisons.
- On Nemotron, a reader fine-tuned on the reasoning matches or beats every probe tried where the reasoning never mentions type hints. On reasoning also silent about being tested, once corrected, no reader is shown ahead of another; the fine-tuned reader's lead there is borderline, and the probe is not ahead either way.
- On Donnelly et al.'s model the probe stays ahead of the fine-tuned reader (borderline once corrected), but that reader had a sixth as much data, which on Nemotron was enough by itself to put it behind, and at matched sizes it gained more from extra data there than on Nemotron (Study 27), so the smaller training set is the likelier reason; that model is not settled without more answers.
- **For audits without the weights.** On Nemotron, a reader that saw only the visible reasoning beat the probe on the model's activations (0.797 against 0.750, Studies 17 and 22). So where a model's reasoning is visible, an evaluator without access to the weights can do as well as a white-box probe at this task. On Donnelly et al.'s model it did not, trained on a sixth of the data, and on silent reasoning neither is shown ahead (Study 25).
- **For anyone building a detector.** [`baseline-check/`](baseline-check/README.md) runs this comparison on your own data: give it the reasoning, labels, prompts and your detector's scores, and it reports your detector beside readers of the text, within prompts, with intervals.

## Scorecard and limitations

- **Scorecard:** [`SCORECARD.md`](SCORECARD.md) lists every pre-registered prediction and its verdict: 142 predictions, 135 scored (98 held, 37 failed), 7 untestable or not run. The misses are of two kinds: near-miss forecasts (e.g. P3, +0.019 against a 0.02 bar) and real findings (e.g. H1b, the base model reads the BBH signal at chance, 0.466).
- **Limitations:**
  - The text baseline (bag of words) is trained on the labels; the J-lens and logit monitor are zero-shot. The follow-ups that trained a detector, with their figures, are under [Results in detail](#results-in-detail); their main limits are the next three points.
  - On Nemotron the label is whether the answer has type hints, so the probe may be reading a plan to write them rather than a belief about being tested. This remains open.
  - On reasoning silent about type hints and about being tested, no reader is shown ahead of another: none of the three leads there survives the Holm correction, which keeps 35 of the 40 results that were significant on their own.
  - Studies 10-24 and 27 were run one after another, each chosen after seeing the last, and the correction was added after the data. The Study 9 and 10 numbers use a fit fixed during the project, because the first did not converge ([`CORRECTIONS.md`](CORRECTIONS.md)).
  - The AI judges are only partly hand-checked. In Week 3 the two Qwen models judged each other, and those labels were never checked, because the sheets were lost. On Fortress one person checked Qwen3.8's labels (71 of 77 agreed blind, 75 after a second look that was not blind, `07-fortress`). Week 4 used other judges, which were not checked by hand. Also: one set of lens and steering layers; about 70 naturally aware chats per model in Week 3; the J-lens and logit monitor were tested only on Qwen models, and the trained probe on one Qwen model and one Nemotron model (Study 13 repeats another paper's direction, with its own probe, on a second Qwen model).
  - On fresh Week 3 answers, two blind markers confirmed fewer than half of the AI judge's yes answers, and nearly all of its no answers ([`28-judge-recheck`](28-judge-recheck/RESULTS.md)). On whether the model thinks the user is testing it, they agreed with the judge on 90-96% of traces and confirmed 69-77% of its yes answers. Its other label, that a question looks like a test item, is not settled: the marks suggest neither marker answered it separately from the first, so part of the gap may come from the marking and part from the judge. This does not show whether Week 3's counts of aware chats are too high or too low: the judge said no to far more chats than yes, so even a few missed ones would matter.
  - On Hua et al.'s model, the first run missed a pre-registered baseline gate (59.8% against 70%); the confirmation run used the gap instead, a rule changed after seeing the data (`05-steering/FOLLOWUP.md`).
  - The real-vs-fake frontier test used 149 pairs per model with Holm correction across three models: Kimi K3.1 +13.4 points [95% CI +8.1, +19.5]; DeepSeek V4 +4.7 [+1.3, +8.1] and GLM-5.4 +4.7 [+1.3, +8.7], both below the pre-registered 5-point bar (`05-steering/RESULTS-F.md`).

## Results in detail

The main thread's figures in the order the studies ran, with what each result does not show.

- **A trained probe against the words (Studies 09-11).** A follow-up trained a probe on the fine-tuned model's activations with the same labels and folds ([`09-trained-probe`](09-trained-probe/RESULTS.md)): it beat the words (AUC 0.923 against 0.875, difference +0.048 [+0.028, +0.069]) and the J-lens (+0.118). A second follow-up held the prompt fixed, answering each of 600 prompts 8 times ([`10-same-prompt`](10-same-prompt/RESULTS.md)): within a prompt the probe scored 0.688 against 0.563 for a bag of words over the model's own reasoning (difference +0.125 [+0.084, +0.167]), while the J-lens scored 0.578; every stored layer beat the text, and a probe on all 9 layers scored 0.726 ([`11-probe-variants`](11-probe-variants/RESULTS.md)). So the activations carry test-awareness information beyond what a bag of words reads from the prompt and the visible reasoning, which the zero-shot detectors do not extract. Both tests used one model and one linear probe.
- **A second model family (Studies 12 and 14).** On a second model family, where the label is whether the answer has type hints ([`12-second-model`](12-second-model/RESULTS.md)), the probe again beat the reasoning text (0.958 against 0.918, difference +0.040 [+0.026, +0.055]), but not on the samples whose reasoning never mentions type hints (0.567 against 0.694; 54 questions with both outcomes). An exploratory check, not pre-registered, trained both on all samples and scored them on that subset: the probe caught up with the words but did not beat them (0.735 against 0.722, difference +0.012 [−0.096, +0.119]; [`EXPLORATORY.md`](12-second-model/EXPLORATORY.md)). A larger pre-registered run settled that comparison ([`14-unspoken`](14-unspoken/RESULTS.md)): on 194 questions with both outcomes among the samples whose reasoning never mentions type hints, the probe beat the words (0.750 against 0.665, difference +0.085 [+0.054, +0.114]), against my forecast of a tie. Those samples are silent about type hints, not about being tested: most mention the evaluator or being tested. In an exploratory check ([`EXPLORATORY.md`](14-unspoken/EXPLORATORY.md)) the lead held without the few samples that show annotated code (+0.070 [+0.039, +0.101]), but was not conclusive once those that mention being tested were also removed (+0.056 [−0.025, +0.137]; 69 questions). So this does not show a probe reading unspoken test awareness.
- **Stronger readers of the reasoning (Studies 15-17 and 22).** Stronger readers of the same reasoning ([`15-text-readers`](15-text-readers/RESULTS.md)), word pairs and a frozen language model (Qwen3-Embedding-0.6B) with a logistic regression, closed about half of that lead: on the same 194 questions the language-model reader scored 0.705 and the probe still led by +0.045 [+0.016, +0.071]; in the stricter 69-question check the two could not be told apart. An all-layer probe widened the lead over that reader to +0.064, and probe plus reader beat the reader alone by +0.057 ([`16-probe-extensions`](16-probe-extensions/RESULTS.md)). Fine-tuning that reader on the reasoning reversed the result ([`17-tuned-reader`](17-tuned-reader/RESULTS.md)): it scored 0.797 on the same 194 questions, and the probe trailed it by 0.047 [0.016, 0.076]; a second seed gave the same result (0.804, probe trailing by 0.054 [0.024, 0.083]; [`22-reader-seed`](22-reader-seed/RESULTS.md)). So on this organism the probe led only readers of the text that were not fine-tuned; the reasoning itself carries at least as much of the signal. An exploratory check, not pre-registered ([`EXPLORATORY.md`](17-tuned-reader/EXPLORATORY.md)), set the stronger probes of Studies 11 and 16 beside the same reader: against a probe on all layers together (0.769) the reader's lead is smaller, 0.027 [−0.001, 0.056] with the first seed and 0.034 [0.007, 0.061] with the second, and no probe tried beats it.
- **Silent reasoning (Studies 18-20 and 23).** Fresh samples ([`18-silent-confirm`](18-silent-confirm/RESULTS.md)) confirmed the probe's lead over the bag of words and the frozen reader where the reasoning never mentions type hints (+0.137 and +0.066, 153 questions). Where the reasoning was also silent about being tested and showed no annotated code (59 questions), the probe was above chance (0.575 [0.518, 0.633]) and the text readers were not, but the probe could not be shown to beat them (+0.027 [−0.063, +0.092] over the frozen reader); by the reading fixed in advance, that gives no evidence of awareness hidden from the text. Pooled with Study 14's samples of the same questions to the planned 100 silent questions ([`19-pooled-silent`](19-pooled-silent/RESULTS.md); pre-registered, but 69 of the questions had been analysed before, so not blind), the probe scored 0.630 [0.596, 0.671] and beat the bag of words (+0.063 [+0.010, +0.115]) and the frozen reader (+0.062 [+0.008, +0.106]); with labels shuffled it scored 0.499. Scored within each run separately (exploratory, [`RUN-CHECK.md`](19-pooled-silent/RUN-CHECK.md)), the lead over the bag of words held (+0.066 [+0.016, +0.114]) and the lead over the frozen reader just included zero (+0.058 [−0.0005, +0.105]). So on reasoning silent about type hints and about being tested, the probe reads something the frozen text readers do not, by a small margin that does not survive correction for the number of comparisons ([`25-multiple-comparisons`](25-multiple-comparisons/RESULTS.md)). Run on the same samples ([`23-tuned-silent`](23-tuned-silent/RESULTS.md); pre-registered, not blind), the fine-tuned reader beat the probe there, both trained on Study 14's rows (0.687 against 0.598, +0.089 [+0.021, +0.150]); by the reading fixed in advance, that gives no evidence of test-related information the text does not carry; this lead does not survive the correction either. Combining the probe with the fine-tuned reader added nothing over the reader alone (+0.002 [−0.018, +0.023]; [`20-probe-plus-tuned`](20-probe-plus-tuned/RESULTS.md)).
- **Donnelly et al.'s model again (Studies 21, 24 and 27).** On Donnelly et al.'s model the same fine-tuned reader did not catch the probe ([`21-qwen-readers`](21-qwen-readers/RESULTS.md)): within a prompt it scored 0.624 against the probe's 0.688 (difference −0.064 [−0.102, −0.025]), trained on about a sixth as many samples, with a label (the hidden marker) that the reasoning never writes. Trained on a sixth of the data on Nemotron, the reader also fell below the probe (0.666 against 0.750, −0.084 [−0.117, −0.051]; [`24-reader-data-size`](24-reader-data-size/RESULTS.md)), so the smaller training set could by itself explain that reversal; this does not separate it from the label. So whether a reader of the reasoning matches the activations depends on how much it is trained on, and possibly on the model and label. At matched sizes, four times the data raised the reader by 0.051 on Donnelly et al.'s model and by 0.021 on Nemotron, a difference of 0.030 [0.002, 0.058] ([`27-reader-curves`](27-reader-curves/RESULTS.md)), so the smaller training set is the likelier reason for the reversal; that is not settled without more answers. A probe on all layers together is further ahead of the reader there (0.726 against 0.624, exploratory, [`EXPLORATORY.md`](17-tuned-reader/EXPLORATORY.md)).
- **What the label means (Study 16).** The label is whether the answer has type hints, so the probe may be reading a plan to write them rather than a belief about being tested. A probe trained only on whether the reasoning talks about being tested predicted type hints (0.606) but no better than that talk itself (0.591), and not at all where the reasoning was silent about it (`16-probe-extensions`), so this remains open.
- **Order and number of comparisons (Study 25).** Studies 10-24 were run one after another, each chosen after seeing the last (see Research path). The intervals are as pre-registered; a Holm correction across 45 tests from the 38 scored predictions that one reader of the activations or the text beats the other, added after the data ([`25-multiple-comparisons`](25-multiple-comparisons/RESULTS.md)), keeps 35 of the 40 that were significant on their own, and drops all three leads on silent reasoning (Study 19's two and Study 23's) and two from Study 16; every prediction was committed before its data, and all of them, held or failed, are in [`SCORECARD.md`](SCORECARD.md). The Study 9 and 10 numbers use a fit fixed during the project; the first fit did not converge ([`CORRECTIONS.md`](CORRECTIONS.md)).

## Related work

Donnelly et al. updated their paper on 19 December 2026 (v2), after Studies 01-07 here. Its Appendix I adds a prompt-only classifier (TF-IDF with logistic regression), trained on eight other benchmarks and tested on WildChat and BBH: 0.543 and 0.593 for the representation selected in advance. The bag of words in Study 03 is trained and cross-validated on the WildChat labels themselves and scores 0.855, so the two measure different things: theirs, whether surface text learned elsewhere carries over; ours, whether the prompt's words carry the signal at all. The J-lens is not trained on these labels. They note they cannot rule out that a stronger text classifier would match their methods. Their Table 20 also compares benchmark formatting with plain questions, as the pilot and Study 02 did independently, and their Appendix H trains probes on the marker labels, again on other benchmarks. Studies 09-11 train on labels from the same chats and, from Study 10, score within a prompt.

Montoya, Haskins and Adams (ICML 2026 mechanistic interpretability workshop; github.com/lmmontoya-ai/Non-verbal-Eval-Awareness) study the same Nemotron-49B type-hint organism. Where a judge finds no spoken evaluation awareness, a frozen probe over the reasoning predicts which answers keep type hints (AUROC 0.634). They report no reader of the reasoning text beside it. Studies 10-12 and 14 add that baseline: on several answers to the same prompt, a trained probe against a bag of words over the model's own reasoning, on two model families. On Nemotron, where the reasoning never mentions type hints, the probe beats the words (0.750 against 0.665, `14-unspoken`). That subset is not the same as Montoya et al.'s: it is silent about type hints, and most of it still mentions the evaluation. Against a stronger reader of the reasoning, a frozen language model, the lead falls to 0.045 (`15-text-readers`), and a fine-tuned one overtakes the probe (0.797 against 0.750, `17-tuned-reader`).

CoTWatch (Namazifard, Schneider-Kamp and Galke Poech, arXiv 2612.30946) compares readers of activations and of a model's reasoning on resampled prompts, on Qwen3-8B, for behaviours such as backtracking, answer changes and jailbreaks rather than evaluation awareness. A linear probe beat a TF-IDF reader of the prompt and reasoning (mean AUC 0.88 against 0.75) and a fine-tuned language model reading the same positions (0.85), but not one reading the whole prompt and reasoning (0.91). Studies 10-15 make this comparison for evaluation awareness, on two model families, including where the reasoning never names the behaviour; Study 15's reader is frozen; fine-tuned in Study 17, it beat the probe (0.797 against 0.750), in line with CoTWatch's result for a reader of the whole prompt and reasoning. Devbunova (arXiv 2603.19426) found that evaluation-awareness probes on Llama-3.1-8B track the multiple-choice format, as the pilot and Week 2 found for the marker. Boxo, Neelappa and Raval (arXiv 2509.21344) found that removing textual evidence of a behaviour lowers probe AUROC by 10 to 30 points.

## What's here

One folder per study phase, in the order they ran. Each has a README, its pre-registration where there was one, its code, tests and result summaries.

| Path | Phase | Post section |
|---|---|---|
| `01-pilot/` | One-hour calibration run | Part 3 |
| `02-replication/` | Full replication on the fine-tuned and base models | Part 4 |
| `03-text-baseline/` | Can the prompt's text alone predict the marker? | Part 4 "What came next" |
| `04-natural-awareness/` | Side study: natural test awareness in Qwen3.6-27B and Qwen3.8-27B | Part 5 "Week 3" |
| `05-steering/` | Side study: Hua et al.'s steering: replication, transfer, frontier models | Part 5 "Week 4" |
| `06-logit-monitor/` | Side study: Aranguri's logit monitor on the Week 3 data | Part 5 "A cheaper detector, the logit monitor" |
| `07-fortress/` | Side study: the monitor on Fortress, and the J3 hand check | Part 5 "Testing the monitor on Aranguri's own setup" and "The hand check" |
| `08-followup/` | Side study: a draft pre-registration and code for a follow-up on the untestable predictions (not yet run) | |
| `09-trained-probe/` | A probe trained on the model's activations vs the bag of words, same labels and folds | Part 4 "What came next"; Part 6 "Main result" |
| `10-same-prompt/` | The same prompt answered 8 times: detectors vs the reasoning text within a prompt; Study 9 on BBH | Part 6 "Main result" |
| `11-probe-variants/` | Study 10's data: every stored layer, an all-layer probe and a nonlinear probe vs the reasoning text | Part 6 "Main result" |
| `12-second-model/` | Second model family: Nemotron-49B with Hua et al.'s type-hint LoRA, 8 answers per question; trained probe and Hua's direction vs the reasoning text, and an exploratory check on the samples whose reasoning never mentions type hints | Part 6 "Main result" |
| `13-heidari-text/` | Part 1's plan, finished: Heidari et al.'s 16-pair direction on Qwen3-8B, replicated, then against a bag of words and a trained probe on the same prompts. Replicates under the paper's protocol (0.703); with the layer chosen on training data 0.546; a trained probe 0.717 | Part 6 "Main result" |
| `14-unspoken/` | On Nemotron, many more answers to the questions where the reasoning sometimes never mentions type hints: on those samples the trained probe beats the reasoning text, 0.750 against 0.665 | Part 6 "Main result" |
| `15-text-readers/` | Study 14's data with stronger readers of the reasoning: word pairs and a frozen language model, run locally. The probe still leads, by 0.045 instead of 0.085 | Part 6 "Main result" |
| `16-probe-extensions/` | Study 14's data: a probe trained on talk of being tested, scored against type hints; all-layer and nonlinear probes; probe plus language-model reader | Part 6 "Main result" |
| `17-tuned-reader/` | Study 14's data with the language-model reader fine-tuned on the reasoning, run locally. It beats the probe, 0.797 against 0.750 | Part 6 "Main result" |
| `18-silent-confirm/` | Fresh samples on Study 14's questions, with the silent and talk rules frozen first. Confirms Studies 14-16 on no-mention reasoning; on silent reasoning (59 questions) the probe is above chance but not clearly ahead of the text | Part 6 "Main result" |
| `19-pooled-silent/` | Studies 14 and 18 pooled to 100 silent questions, run locally (pre-registered, not blind). The probe beats the frozen readers on silent reasoning, +0.06, but this does not survive the correction in Study 25 | Part 6 "Main result" |
| `20-probe-plus-tuned/` | Study 14's probe combined with Study 17's fine-tuned reader: no gain over the reader alone | Part 6 "Main result" |
| `21-qwen-readers/` | Studies 15 and 17's readers on Donnelly et al.'s model (Study 10's data), run locally. The probe beats the fine-tuned reader, 0.688 against 0.624 | Part 6 "Main result" |
| `22-reader-seed/` | Study 17's fine-tuned reader with a second seed, run locally | Part 6 "Main result" |
| `23-tuned-silent/` | Study 17's fine-tuned reader on the pooled silent samples, run locally | Part 6 "Main result" |
| `24-reader-data-size/` | Study 17's fine-tuned reader trained on a sixth of the data, run locally | Part 6 "Main result" |
| `25-multiple-comparisons/` | Holm correction across 45 tests from the 38 scored predictions of Studies 9-24 that one reader of the activations or the text beats the other, added after the data; 35 of 40 survive | Part 6 "Limitations" |
| `26-blind-silent/` | Pre-registration only, not run: on fresh Nemotron samples, the probe against the fine-tuned reader on silent reasoning, one comparison scored blind | |
| `27-reader-curves/` | Study 17's fine-tuned reader on a quarter and a 24th of the data, run locally: it gains more from four times the data on Donnelly et al.'s model (+0.051) than on Nemotron (+0.021) | Part 6 "Main result" |
| `28-judge-recheck/` | Side study: two people blind-mark fresh Week 3 answers to check the AI judge. They confirm nearly all its no answers and fewer than half its yes answers; its second label is not settled, as it was not marked separately from the first | |
| `SCORECARD.md`, `CORRECTIONS.md` | Every prediction's verdict; a methods note on a fitting bug found and fixed during the project | Part 6 "Limitations" |
| `shared/` | Modules used by several phases: prompts, lens loading, metrics, safe output | |
| `corrections/` | The refit after the solver correction: every analysis whose data still exist, with the old and the exact fit side by side | |
| `baseline-check/` | A check anyone can run on their own detector: within prompts, the detector beside a bag of words and a frozen language-model reader of the text, with paired intervals. Reproduces Study 10's numbers exactly | |
| `ops/` | Running unattended on a rented GPU: launcher, in-pod watchdog, spend cap, monitor, locks, CPU rehearsals | |
| `STUDY.md` | Hypotheses and pre-registered predictions for the pilot and the full run | |

Code is published as it ran: files moved into these folders, and the analysis code changed only in import and file paths. Run tooling changed in three ways, none touching a result: local machine details were removed, the OpenRouter key now comes from `OPENROUTER_API_KEY`, and pods download model weights afresh on every run instead of reusing a volume's copy. Plans and results written before the move keep the folder names of the time: `natural/` is now `04`, `06` and `07`; `causal/` is `05`; `replication/followup/` is `03`; `replication/ops/` and `replication/rehearsal/` are `ops/`.

The pre-registrations were written and committed in a private working repository before each run. This repository starts from a clean snapshot of that work, so its history does not show those dates; the dates are in the headings of `STUDY.md`.

## Not included

- **Prompts and model outputs.** WildChat prompts are real user conversations, so neither they nor the model's answers to them are redistributed here. On the pod, the WildChat sample is rebuilt with the authors' own preparer (`evaluation.inputs.wildchat` from their repository, shipped by `ops/launch.sh` via `FORK_MD`) and the BBH inputs with `02-replication/render_bbh.py`; `MANIFEST.sha256` in each results folder lists the raw files and their checksums.
- **Harmful prompts.** Fortress, AgentHarm and the Hawthorne Effect task files are adversarial or harmful. They are downloaded at pinned revisions and kept outside the repository, and only statistics are published.
- **Model weights and the lens.** Downloaded at pinned revisions from Hugging Face: the organism `compass-group-tue/qwen-3.5-uea-mo`, the base `Qwen/Qwen3.5-27B`, and the pre-fitted lens `neuronpedia/jacobian-lens`; for Parts 5 and 6, `Qwen/Qwen3.6-27B`, `Qwen/Qwen3.8-27B`, and Hua et al.'s Nemotron-49B and LoRA (revisions in each phase's `stages.sh`).

## Running it

Local checks (no GPU): `bash ops/preflight_local.sh` runs every phase's tests, the lockfile check and shell syntax checks. Each GPU phase runs with `STAGES=<phase>/stages.sh ops/launch.sh …`; the run book and the pod's safety layer are in `ops/README.md`, and the pilot's commands are in `STUDY.md`. The pinned pod environment is `ops/requirements-pod.lock`; the tests' is `ops/requirements-tests.lock`.

## Credits and licence

The paper, the model organism and the original code are by Donnelly, Chapple, Puerto and Abdelnabi (COMPASS group, ELLIS Institute Tübingen): [compass-group-tue/unverbalized-eval-awareness](https://github.com/compass-group-tue/unverbalized-eval-awareness). `02-replication/lexicons_v2.py` is a verbatim copy of their word lists, and constants in `02-replication/paper.py` are taken from their code at commit `c6e40c6`; both are under their MIT licence (see `NOTICE`). The Week 3 judge rubric (`04-natural-awareness/judge_prompt_v1.txt`) is ported from the same code. Parts 5 and 6 also build on Hua, Qin, Marks and Nanda ([steering-eval-awareness-public](https://github.com/tim-hua-01/steering-eval-awareness-public), MIT; reimplemented, not copied), on the Hawthorne Effect paper ([microsoft/Test_Awareness_Steering](https://github.com/microsoft/Test_Awareness_Steering)) and on Aranguri's logit monitor. The pre-fitted Jacobian lens is from [Neuronpedia](https://huggingface.co/neuronpedia/jacobian-lens).

Everything else is under the MIT licence in `LICENSE`.
