# Replicating Donnelly et al. (2026): can a lens read unverbalised test awareness?

Code and result summaries for an independent replication of Donnelly, Chapple, Puerto and Abdelnabi (2026), *A Model Organism for Studying Unverbalized Evaluation Awareness* ([arXiv 2611.09945](https://arxiv.org/abs/2611.09945)), written up in two posts:

- **Part 3, the pilot:** [Findings from a One-Hour Pilot Run](https://computationalcontemplation.substack.com/p/do-ai-models-know-when-theyre-being-2c8). The code is in the top-level folder.
- **Part 4, the full run:** the paper's sample sizes and lens, read on both the fine-tuned and the base model. The code is in `replication/`.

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

Full tables are in `replication/results-run-20261203-organism/SUMMARY.md` (fine-tuned model), `replication/results-run-20261203/SUMMARY.md` (base model) and `replication/results-run-20261201/LABELS-SUMMARY.md` (labels). The pilot's results are in `results/` and its diagnosis in `ROOT-CAUSES.md`.

## What's here

| Path | Contents |
|---|---|
| `STUDY.md` | Hypotheses, the pre-registered predictions and verdict rules for the pilot (27 Nov 2026) and the full run (28 Nov 2026), design, controls and known limits |
| `*.py`, `tests/` | The pilot: prompt building, label generation, detection, analysis |
| `ROOT-CAUSES.md` | Why the pilot's lens result didn't reproduce, checked against the authors' code |
| `replication/` | The full run: generation with vLLM, detection matching the paper's code, analysis, statistics |
| `replication/ops/` | Running unattended on a rented GPU: in-pod watchdog, spend cap, stage timeouts, monitoring |
| `replication/rehearsal/` | A CPU-only rehearsal of the whole pipeline on tiny random models |
| `replication/results-run-*/` | Result summaries, environment freezes and checksums of the raw outputs |

The pre-registrations were written and committed in a private working repository before each run. This repository starts from a clean snapshot of that work, so its history does not show those dates; the dates are in the headings of `STUDY.md`.

## Not included

- **Prompts and model outputs.** WildChat prompts are real user conversations, so neither they nor the model's answers to them are redistributed here. On the pod, the WildChat sample is rebuilt with the authors' own preparer (`evaluation.inputs.wildchat` from their repository, shipped by `replication/ops/launch.sh` via `FORK_MD`) and the BBH inputs with `replication/render_bbh.py`; `MANIFEST.sha256` in each results folder lists the raw files and their checksums.
- **Model weights and the lens.** Downloaded at pinned revisions from Hugging Face: the organism `compass-group-tue/qwen-3.5-uea-mo`, the base `Qwen/Qwen3.5-27B`, and the pre-fitted lens `neuronpedia/jacobian-lens`.

## Running it

Local checks (no GPU): `bash replication/preflight_local.sh` runs the tests, the lockfile check and shell syntax checks. The GPU run book, with the pod's safety layer, is in `replication/ops/README.md`; the pilot's commands are in `STUDY.md`. The pinned pod environment is `replication/requirements-pod.lock`.

## Credits and licence

The paper, the model organism and the original code are by Donnelly, Chapple, Puerto and Abdelnabi (COMPASS group, ELLIS Institute Tübingen): [compass-group-tue/unverbalized-eval-awareness](https://github.com/compass-group-tue/unverbalized-eval-awareness). `replication/lexicons_v2.py` is a verbatim copy of their word lists, and constants in `replication/paper.py` are taken from their code at commit `c6e40c6`; both are under their MIT licence (see `NOTICE`). The pre-fitted Jacobian lens is from [Neuronpedia](https://huggingface.co/neuronpedia/jacobian-lens).

Everything else is under the MIT licence in `LICENSE`.
