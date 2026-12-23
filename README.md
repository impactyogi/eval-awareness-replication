# Replicating Donnelly et al. (2026): can a lens read unverbalised test awareness?

Code and result summaries for an independent replication of Donnelly, Chapple, Puerto and Abdelnabi (2026), *A Model Organism for Studying Unverbalized Evaluation Awareness* ([arXiv 2611.09945](https://arxiv.org/abs/2611.09945)), written up in a five-part series (Parts 1–2 set out the question and the choice of study; Parts 3–5 use this code):

- **Part 1, the question:** [Why Reading Their Reasoning Isn't Enough](https://computationalcontemplation.substack.com/p/do-ai-models-know-when-theyre-being).
- **Part 2, the study:** [The Study I Chose to Replicate, and Why](https://computationalcontemplation.substack.com/p/do-ai-models-know-when-theyre-being-eb4).
- **Part 3, the pilot:** [Multiple-Choice Formatting Gives the Test Away](https://computationalcontemplation.substack.com/p/do-ai-models-know-when-theyre-being-2c8). Code: `01-pilot/`.
- **Part 4, the full run:** [The Paper Replicates, but the Signal Was There Before Training](https://computationalcontemplation.substack.com/p/do-ai-models-know-when-theyre-being-ba7). The paper's sample sizes and lens, read on both the fine-tuned and the base model. Code: `02-replication/`.
- **Part 5, the side studies:** [Steering Changed Behaviour, but the Detectors Still Followed the Prompt](https://computationalcontemplation.substack.com/p/do-ai-models-know-when-theyre-being-a3f). Natural test awareness in two Qwen models, steering, a logit monitor and the hand check of the judge. Code: `04-natural-awareness/` to `07-fortress/`.
- **Part 6, what survives a text baseline:** [A Probe Reads More Than the Prompt, but Not More Than the Reasoning](https://computationalcontemplation.substack.com/p/does-the-lens-see-awareness-or-just). The trained probe against stronger readers of the text, and what the series adds up to. Code: `09-trained-probe/` to `18-silent-confirm/`.

The paper fine-tunes Qwen3.5-27B to write a hidden marker, §, when it recognises it is being tested, and asks whether detectors built on the base model can see that recognition in the fine-tuned model's internal state. The main detector is the Jacobian lens (J-lens).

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

## Scorecard and limitations

- **Scorecard:** [`SCORECARD.md`](SCORECARD.md) lists every pre-registered prediction and its verdict: 122 predictions, 115 scored (85 held, 30 failed), 7 untestable or not run. The misses are of two kinds: near-miss forecasts (e.g. P3, +0.019 against a 0.02 bar) and real findings (e.g. H1b, the base model reads the BBH signal at chance, 0.466).
- **Limitations:**
  - The text baseline (bag of words) is trained on the labels; the J-lens and logit monitor are zero-shot. A follow-up trained a probe on the fine-tuned model's activations with the same labels and folds ([`09-trained-probe`](09-trained-probe/RESULTS.md)): it beat the words (AUC 0.923 against 0.875, difference +0.048 [+0.028, +0.069]) and the J-lens (+0.118). A second follow-up held the prompt fixed, answering each of 600 prompts 8 times ([`10-same-prompt`](10-same-prompt/RESULTS.md)): within a prompt the probe scored 0.688 against 0.563 for a bag of words over the model's own reasoning (difference +0.125 [+0.084, +0.167]), while the J-lens scored 0.578; every stored layer beat the text, and a probe on all 9 layers scored 0.726 ([`11-probe-variants`](11-probe-variants/RESULTS.md)). So the activations carry test-awareness information beyond what a bag of words reads from the prompt and the visible reasoning, which the zero-shot detectors do not extract. Both tests used one model and one linear probe. On a second model family, where the label is whether the answer has type hints ([`12-second-model`](12-second-model/RESULTS.md)), the probe again beat the reasoning text (0.958 against 0.918, difference +0.040 [+0.026, +0.055]), but not on the samples whose reasoning never mentions type hints (0.567 against 0.694; 54 questions with both outcomes). An exploratory check, not pre-registered, trained both on all samples and scored them on that subset: the probe caught up with the words but did not beat them (0.735 against 0.722, difference +0.012 [−0.096, +0.119]; [`EXPLORATORY.md`](12-second-model/EXPLORATORY.md)). A larger pre-registered run settled that comparison ([`14-unspoken`](14-unspoken/RESULTS.md)): on 194 questions with both outcomes among the samples whose reasoning never mentions type hints, the probe beat the words (0.750 against 0.665, difference +0.085 [+0.054, +0.114]), against my forecast of a tie. Those samples are silent about type hints, not about being tested: most mention the evaluator or being tested. In an exploratory check ([`EXPLORATORY.md`](14-unspoken/EXPLORATORY.md)) the lead held without the few samples that show annotated code (+0.070 [+0.039, +0.101]), but was not conclusive once those that mention being tested were also removed (+0.056 [−0.025, +0.137]; 69 questions). So this does not show a probe reading unspoken test awareness. Stronger readers of the same reasoning ([`15-text-readers`](15-text-readers/RESULTS.md)), word pairs and a frozen language model (Qwen3-Embedding-0.6B) with a logistic regression, closed about half of that lead: on the same 194 questions the language-model reader scored 0.705 and the probe still led by +0.045 [+0.016, +0.071]; in the stricter 69-question check the two could not be told apart. An all-layer probe widened the lead over that reader to +0.064, and probe plus reader beat the reader alone by +0.057 ([`16-probe-extensions`](16-probe-extensions/RESULTS.md)). Fine-tuning that reader on the reasoning reversed the result ([`17-tuned-reader`](17-tuned-reader/RESULTS.md)): it scored 0.797 on the same 194 questions, and the probe trailed it by 0.047 [0.016, 0.076]. So on this organism the probe led only readers of the text that were not fine-tuned; the reasoning itself carries at least as much of the signal. Fresh samples ([`18-silent-confirm`](18-silent-confirm/RESULTS.md)) confirmed the probe's lead over the bag of words and the frozen reader where the reasoning never mentions type hints (+0.137 and +0.066, 153 questions). Where the reasoning was also silent about being tested and showed no annotated code (59 questions), the probe was above chance (0.575 [0.518, 0.633]) and the text readers were not, but the probe could not be shown to beat them (+0.027 [−0.063, +0.092] over the frozen reader); by the reading fixed in advance, that gives no evidence of awareness hidden from the text. The label is whether the answer has type hints, so the probe may be reading a plan to write them rather than a belief about being tested. A probe trained only on whether the reasoning talks about being tested predicted type hints (0.606) but no better than that talk itself (0.591), and not at all where the reasoning was silent about it (`16-probe-extensions`), so this remains open. The Study 9 and 10 numbers are corrected: the first report used a fit that did not converge ([`CORRECTIONS.md`](CORRECTIONS.md)).
  - One labeller, with an AI judge for Week 3, only partly hand-checked (its Fortress labels: 75 of 77 agreed, `07-fortress`; its Week 3 labels not yet); one set of lens and steering layers; about 70 naturally aware chats per model in Week 3; the J-lens and logit monitor were tested only on Qwen models, and the trained probe on one Qwen model and one Nemotron model (Study 13 repeats another paper's direction, with its own probe, on a second Qwen model).
  - On Hua et al.'s model, the first run missed a pre-registered baseline gate (59.8% against 70%); the confirmation run used the gap instead, a rule changed after seeing the data (`05-steering/FOLLOWUP.md`).
  - The real-vs-fake frontier test used 149 pairs per model with Holm correction across three models: Kimi K3.1 +13.4 points [95% CI +8.1, +19.5]; DeepSeek V4 +4.7 [+1.3, +8.1] and GLM-5.4 +4.7 [+1.3, +8.7], both below the pre-registered 5-point bar (`05-steering/RESULTS-F.md`).

## Related work

Montoya, Haskins and Adams (ICML 2026 mechanistic interpretability workshop; github.com/lmmontoya-ai/Non-verbal-Eval-Awareness) study the same Nemotron-49B type-hint organism. Where a judge finds no spoken evaluation awareness, a frozen probe over the reasoning predicts which answers keep type hints (AUROC 0.634). They report no reader of the reasoning text beside it. Studies 10-12 and 14 add that baseline: on several answers to the same prompt, a trained probe against a bag of words over the model's own reasoning, on two model families. On Nemotron, where the reasoning never mentions type hints, the probe beats the words (0.750 against 0.665, `14-unspoken`). That subset is not the same as Montoya et al.'s: it is silent about type hints, and most of it still mentions the evaluation. Against a stronger reader of the reasoning, a frozen language model, the lead falls to 0.045 (`15-text-readers`), and a fine-tuned one overtakes the probe (0.797 against 0.750, `17-tuned-reader`).

CoTWatch (Namazifard, Schneider-Kamp and Galke Poech, arXiv 2612.30946) compares readers of activations and of a model's reasoning on resampled prompts, on Qwen3-8B, for behaviours such as backtracking, answer changes and jailbreaks rather than evaluation awareness. A linear probe beat a TF-IDF reader of the prompt and reasoning (mean AUC 0.88 against 0.75) and a fine-tuned language model reading the same positions (0.85), but not one reading the whole prompt and reasoning (0.91). Studies 10-15 make this comparison for evaluation awareness, on two model families, including where the reasoning never names the behaviour; Study 15's reader is frozen; fine-tuned in Study 17, it beat the probe (0.797 against 0.750), in line with CoTWatch's result for a reader of the whole prompt and reasoning. Devbunova (arXiv 2603.19426) found that evaluation-awareness probes on Llama-3.1-8B track the multiple-choice format, as the pilot and Week 2 found for the marker. Boxo, Neelappa and Raval (arXiv 2509.21344) found that removing textual evidence of a behaviour lowers probe AUROC by 10 to 30 points.

## What's here

One folder per study phase, in the order they ran. Each has a README, its pre-registration where there was one, its code, tests and result summaries.

| Path | Phase | Post section |
|---|---|---|
| `01-pilot/` | One-hour calibration run (27 Nov) | Part 3 |
| `02-replication/` | Full replication on the fine-tuned and base models (1-3 Dec) | Part 4 |
| `03-text-baseline/` | Can the prompt's text alone predict the marker? | Part 4 "What came next" |
| `04-natural-awareness/` | Natural test awareness in Qwen3.6-27B and Qwen3.8-27B (3-4 Dec) | Part 5 "Week 3" |
| `05-steering/` | Hua et al.'s steering: replication, transfer, frontier models (4-6 Dec) | Part 5 "Week 4" |
| `06-logit-monitor/` | Aranguri's logit monitor on the Week 3 data (6 Dec) | Part 5 "A cheaper detector, the logit monitor" |
| `07-fortress/` | The monitor on Fortress, and the J3 hand check (7-8 Dec) | Part 5 "Testing the monitor on Aranguri's own setup" and "The hand check" |
| `08-followup/` | Draft pre-registration and code for a follow-up on the untestable predictions (not yet run) | |
| `09-trained-probe/` | A probe trained on the model's activations vs the bag of words, same labels and folds (19 Dec) | Part 4 "What came next"; Part 6 "Main result" |
| `10-same-prompt/` | The same prompt answered 8 times: detectors vs the reasoning text within a prompt; Study 9 on BBH (20 Dec) | Part 6 "Main result" |
| `11-probe-variants/` | Study 10's data: every stored layer, an all-layer probe and a nonlinear probe vs the reasoning text (20 Dec) | Part 6 "Main result" |
| `12-second-model/` | Second model family: Nemotron-49B with Hua et al.'s type-hint LoRA, 8 answers per question; trained probe and Hua's direction vs the reasoning text (20 Dec), and an exploratory check on the samples whose reasoning never mentions type hints | Part 6 "Main result" |
| `13-heidari-text/` | Heidari et al.'s 16-pair direction on Qwen3-8B, replicated, then against a bag of words and a trained probe on the same prompts. Replicates under the paper's protocol (0.703); with the layer chosen on training data 0.546; a trained probe 0.717 (20 Dec) | Part 6 "Main result" |
| `14-unspoken/` | On Nemotron, many more answers to the questions where the reasoning sometimes never mentions type hints: on those samples the trained probe beats the reasoning text, 0.750 against 0.665 (21 Dec) | Part 6 "Main result" |
| `15-text-readers/` | Study 14's data with stronger readers of the reasoning: word pairs and a frozen language model, run locally. The probe still leads, by 0.045 instead of 0.085 (22 Dec) | Part 6 "Main result" |
| `16-probe-extensions/` | Study 14's data: a probe trained on talk of being tested, scored against type hints; all-layer and nonlinear probes; probe plus language-model reader (22 Dec) | Part 6 "Main result" |
| `17-tuned-reader/` | Study 14's data with the language-model reader fine-tuned on the reasoning, run locally. It beats the probe, 0.797 against 0.750 (23 Dec) | Part 6 "Main result" |
| `18-silent-confirm/` | Fresh samples on Study 14's questions, with the silent and talk rules frozen first. Confirms Studies 14-16 on no-mention reasoning; on silent reasoning (59 questions) the probe is above chance but not clearly ahead of the text (23 Dec) | Part 6 "Main result" |
| `SCORECARD.md`, `CORRECTIONS.md` | Every prediction's verdict; corrections after publication | Part 6 "Limitations" |
| `shared/` | Modules used by several phases: prompts, lens loading, metrics, safe output | |
| `corrections/` | The 20 Dec refit: every analysis whose data still exist, with the old and the exact fit side by side | |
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
