# 01 · Pilot (27 Nov 2026)

**Post:** Part 3, [Findings from a One-Hour Pilot Run](https://computationalcontemplation.substack.com/p/do-ai-models-know-when-theyre-being-2c8); summarised in Part 5 as "Pilot (27 Nov): not usable yet".

A one-hour calibration run on smaller samples. It did not reproduce the paper's lens result. `ROOT-CAUSES.md` traces that to seven differences from the authors' code, all fixed in `../02-replication/`.

| File | Role |
|---|---|
| `generate_labels.py` | Fine-tuned model's answers; label = the § marker after `</think>` |
| `detect.py` | Base model's activations, the lens readouts, the "ask" baseline |
| `analyse.py`, `buckets.py`, `contrast.py` | AUCs with bootstrap intervals, format and style checks |
| `results/` | Summaries and the check against the predictions (`RESULTS-vs-PREDICTIONS.md`) |
| `ROOT-CAUSES.md` | Why the pilot differs from the paper |

Prompts come from `../shared/data.py`. The hypotheses, predictions and run commands are in `../STUDY.md`. The commands run from this folder, so `data/` and `results/` are written here, as in the original run.
