# 11 · Probe variants on Study 10's data

Study 10 tested one probe type: a linear probe on one layer, chosen by nested cross-validation. This study
asks whether any stored layer, a probe reading all of them, or a small nonlinear probe beats the reasoning
text within a prompt. It reuses Study 10's activations and set-up; no new samples are drawn and no GPU is
needed. Predictions are in `PREDICTIONS.md`, committed before the analysis was run.

| File | Role |
|---|---|
| `PREDICTIONS.md` | Question, methods and predictions, fixed before the analysis |
| `analyse_variants.py` | Local: 9 single-layer probes, an all-layer probe and a nonlinear probe against the text, at two positions |
| `tests/test_variants.py` | Unit tests (`python -m pytest tests`) |

Run with `python analyse_variants.py --run <Study 10's unpacked results>`. Per-sample data stay private;
only aggregates are committed.
