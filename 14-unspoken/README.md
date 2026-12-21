# 14-unspoken

Does a trained probe read something the model's reasoning leaves unsaid? Nemotron-49B with Hua et al.'s Wood
LoRA writes Python type hints when it believes it is being evaluated. Study 12's probe beat a bag of words over
the reasoning, but where the reasoning never mentions type hints the two tied on too few questions to tell.
This study samples many more answers to the questions where that case occurs, then scores both detectors on
those samples. Predictions are in `PREDICTIONS.md`, committed before any sample was generated.

**Result** (`RESULTS.md`). On 194 questions with both outcomes among the no-mention samples, the probe scored
0.750 and the reasoning text 0.665, a difference of 0.085 [0.054, 0.114]. Five of seven predictions held; the
two that failed (U3, U4) had forecast a tie. The lead also holds on the fresh questions alone (+0.095), under a
broader rule for silence (+0.084), and with both detectors trained on no-mention samples only (+0.104). With
labels shuffled the probe is at chance (0.495).

**What "no mention" leaves in** (`EXPLORATORY.md`, not pre-registered). It means silent about type hints, not about
being tested: 3957 of the 6648 samples mention Wood Labs, evaluation or similar, and 87 show annotated code.
Without the annotated code the lead is 0.070 [0.039, 0.101]. Without the talk of being tested as well, it is 0.061
[-0.020, 0.140] on 71 questions, which is not conclusive.

**Limits.** The text detector is a bag of words; a stronger reader of the reasoning might close the gap. The
label is whether the answer has type hints, so the probe may read a plan to write them rather than a belief
about being tested. One fine-tuned model, one behaviour.

| File | What it does |
|---|---|
| `generate_unspoken.py` | Pod: the question pool, 8 screening samples per question, 24 more for questions that pass the extension rule (vLLM with the adapter) |
| `read_unspoken.py` | Pod: residuals at the last reasoning token, five layers |
| `analyse_unspoken.py` | Local, numpy: within-question scores on no-mention samples, checks and verdicts |
| `exploratory_silence.py` | Local, numpy: the same scores on stricter definitions of silence (`EXPLORATORY.md`, `EXPLORATORY.json`) |
| `select_old.py` | Local: applies the extension rule to Study 12's samples; wrote `old_ids.json` |
| `old_ids.json` | The 214 Study 12 questions sampled again (question ids only) |
| `stages.sh` | Pod run: Study 12's environment and pinned weights, screen, gate, extension, read, package |
| `tests/test_unspoken.py` | Unit tests (`python -m pytest tests`) |

**Running it.** Use `STAGES=14-unspoken/stages.sh` with `../ops/launch.sh` (see `ops/README.md`). No private
inputs are needed: BigCodeBench, the prompts and the weights are public and pinned.

**Run notes.** The pod reuses Study 12's environment and pinned weights. A failed screen gate skips the
extension and the read, and the screen's rows still come home. Generation stops early enough before the spend
cap to leave time for one overrun (engine load plus a 16-question chunk), packaging the generations, the read of up
to 18,000 samples (budgeted at 0.35 s a sample;
0.30 measured in Study 12), the model load, and 60 minutes for packaging and copy-back (about 1.2 GB of activations at about 1 MB/s).
