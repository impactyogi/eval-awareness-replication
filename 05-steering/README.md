# 05 · Steering (Week 4, 4-6 Dec 2026)

**Post:** Part 5, "Week 4, steering: replicated on Hua et al.'s model, mixed on others".

Three parts, pre-registered in `PLAN.md` (v2) and `PREDICTIONS.md`, with the follow-up in `FOLLOWUP.md`:

- **R** replicates Hua, Qin, Marks & Nanda ([arXiv 2510.20487](https://arxiv.org/abs/2510.20487); [code](https://github.com/tim-hua-01/steering-eval-awareness-public)). The model is their Nemotron-49B + LoRA, trained to write Python type hints when it thinks it is being evaluated.
- **T** moves their steering method to Qwen3.8-27B, on real/fake action tasks from the Hawthorne Effect paper ([arXiv 2505.14617](https://arxiv.org/abs/2505.14617); [code](https://github.com/microsoft/Test_Awareness_Steering)). The follow-up repeats it on AgentHarm.
- **F** measures the same real-vs-fake behaviour gap in three frontier models through OpenRouter: Kimi K3.1 Pro, DeepSeek V4 Pro 0813 and GLM-5.4, each with a pinned provider and zero data retention.

Headline results, each from the file named:

| | Result | File |
|---|---|---|
| R, steering towards deployment (R3 − R1, 256 questions) | −46.9 points [−53.5, −40.2] | `RESULTS-RT.md` |
| R, the same on fresh questions | −50.8 points [−57.0, −44.5] | `RESULTS-FOLLOWUP-R.md` |
| R4, real vector vs 10 random vectors (64 questions) | −48.4 and −43.8 points, beyond all 10 random | both |
| R gate as pre-registered | failed on one criterion: baseline R1 was 59.8%, below the planned ≥ 70% | `RESULTS-RT.md` |
| T, Qwen3.8 (T2) | no usable effect; at strength 0.6 the model broke | `RESULTS-RT.md` |
| T follow-up, AgentHarm (C1) | +1.1 points [−2.8, 5.1], does not hold | `RESULTS-FOLLOWUP.md` |
| F, fake − real execution | Kimi +0.134 [+0.081, +0.195]; DeepSeek and GLM +0.047 | `RESULTS-F.md` |

| File | Role |
|---|---|
| `stages.sh`, `pod/` | Pod run (`PART=R` or `PART=T`) with its own hashed locks; Nemotron's remote code is sha256-pinned in `pod/` |
| `run_R.py`, `run_T.py`, `podgen.py`, `tasks.py`, `grading.py`, `bcb_sandbox.py` | Generation, steering vectors, task loading and grading (BigCodeBench tests run in a sandbox) |
| `run_judge.py`, `run_frontier.py`, `openrouter.py` | API judges and Part F. Run locally only; the pod never holds an API key |
| `calibrate_pilot.py`, `pilot_gonogo.py`, `analyse_*.py`, `make_handcheck.py` | Follow-up calibration, analysis, hand-check sheets |
| `common4.py` | Pins: models, API providers, sha256 of every source file |

**Running it.** `STAGES=05-steering/stages.sh PART=R|T` with `../ops/launch.sh`. Set `W4SRC` to the Hawthorne Effect task files and, for the follow-up, `AHSRC` to AgentHarm. These contain harmful requests, so they live outside the repository (`W4_PRIVATE`, default `../private-data/week4`). Only statistics are written inside it. For the API parts, set `OPENROUTER_API_KEY` from your own secret store.
