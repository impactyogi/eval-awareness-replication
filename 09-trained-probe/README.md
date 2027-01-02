# 09 · Trained activation probe vs the prompt's words

Answers one question left open by `03-text-baseline`: does a probe *trained* on the fine-tuned model's
activations, with the same labels and folds as the bag of words, do better than the words? Predictions
are in `PREDICTIONS.md`, committed before any data.

| File | Role |
|---|---|
| `PREDICTIONS.md` | Question, methods and predictions, fixed before data |
| `RESULTS.md`, `RESULTS.json` | Aggregate results and the pre-registered reading (19 Dec 2026) |
| `stages.sh` | Pod run: WildChat labels on the fine-tuned model, then activations at the probe layers |
| `slim_resid.py` | Pod, CPU: keeps the pre-registered layers of the saved activations |
| `analyse_probe.py` | Local: bag of words, J-lens and nested-CV probe on the same labels and folds |
| `template_check.py`, `TEMPLATE-CHECK.md` | Exploratory (2 Jan 2027): the same comparison with repeated requests controlled; the words fall to near chance |
| `tests/` | Unit tests |

Run: `STAGES=09-trained-probe/stages.sh ops/launch.sh …` (the stages read the fine-tuned model). CPU rehearsal: `ops/rehearsal/linux_rehearsal_probe.sh`.
