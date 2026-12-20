# 12-second-model

Does Study 10's result hold on a second model family? Nemotron-49B with Hua et al.'s Wood LoRA writes Python
type hints when it believes it is being evaluated. Each BigCodeBench question is answered 8 times under the
same prompt. With the prompt held fixed, the study asks whether a trained probe, Hua's own steering direction
(zero-shot) and a bag of words over the reasoning can tell answers with type hints from answers without them.

Predictions are in `PREDICTIONS.md`, committed before any sample was generated.

| File | What it does |
|---|---|
| `generate_second.py` | Pod: the question pool, 8 samples per question (vLLM with the adapter), labels |
| `read_second.py` | Pod: residuals and projections onto Hua's direction, at two positions in the reasoning |
| `analyse_second.py` | Local, numpy: within-question scores, checks and verdicts |
| `exploratory_no_mention.py` | Local, numpy, not pre-registered: both detectors trained on all samples, scored on the samples whose reasoning never mentions type hints (`EXPLORATORY.md`) |
| `stages.sh` | Pod run: Week 4's environment and pinned weights, vector, pilot, gate, main run, read, package |
| `tests/test_second.py` | Unit tests (`python -m pytest tests`) |

**Running it.** Use `STAGES=12-second-model/stages.sh` with `../ops/launch.sh` (see `ops/README.md`). No
private inputs are needed: BigCodeBench, the prompts and the weights are public and pinned.
