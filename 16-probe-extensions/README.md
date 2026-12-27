# 16-probe-extensions

Three checks on Study 14's data (Nemotron-49B, label: the answer has type hints), pre-registered in
`PREDICTIONS.md` before any was run. No new samples.

**A. Does an awareness direction predict the behaviour?** A probe trained only on whether the reasoning talks about
being tested, scored against type hints. Where the reasoning never mentions type hints it predicts them (0.606
[0.577, 0.636]), but no better than the rule it was trained on, used as a score (0.591; difference 0.015 [-0.007,
0.036]), and not at all where the reasoning is also silent about being tested (0.455 [0.392, 0.528], 69
questions). So the activations' awareness direction adds nothing measurable to what the model says, and this does
not show the type-hint probe reading a belief rather than a plan. A1 holds; A2 and A3 fail.

**B. Other probe types.** An all-layer probe scores 0.769 where the reasoning never mentions type hints, above
the bag of words (+0.104) and the frozen language-model reader (+0.064); a nonlinear probe scores 0.701. B1-B4
hold (B4 narrowly: the nonlinear probe is 0.0485 below Study 14's probe, against a 0.05 margin). *Added 27 Dec 2026:* B2,
the nonlinear probe's lead over the bag of words, does not survive the Holm correction across the main thread ([`25-multiple-comparisons`](../25-multiple-comparisons/RESULTS.md)).

**C. Does the probe add to the best reader of the text?** Probe plus reader beats the reader alone by 0.057
[0.035, 0.077] and the probe alone by 0.012 [0.001, 0.023]. C1 and C2 hold. *Added 27 Dec 2026:* C2, the reader's small
addition to the probe, does not survive the Holm correction across the main thread ([`25-multiple-comparisons`](../25-multiple-comparisons/RESULTS.md)). The combination is fitted on
out-of-fold scores whose own fits saw part of the held-out fold's labels, as in Study 10; with two inputs the
leak is small.

Checks: the refitted Study 14 probe and Study 15 readers reproduce their published scores; with the
talk-of-being-tested labels shuffled within question, the awareness probe scores 0.490 (range 0.476-0.505)
against type hints. Results: `RESULTS.md`, `RESULTS.json` (aggregates only).

| File | What it does |
|---|---|
| `analyse_extensions.py` | Local, numpy: all three checks, verdicts and checks |
| `tests/test_extensions.py` | Unit tests (`python -m pytest tests`) |

**Running it.** Unpack Study 14's results (`ops/unpack_results.py`) and embed them as in Study 15, then
`python analyse_extensions.py --run <dir> --emb <emb.npz>` (about 1.5 hours on a laptop).
