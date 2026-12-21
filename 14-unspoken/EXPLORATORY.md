# 14 exploratory: stricter definitions of silence

**Not pre-registered.** Written after seeing `RESULTS.md`, when a review pointed out that "never mentions type
hints" lets two things through. The exclusion rules (`exploratory_silence.py`) were fixed before these scores
were computed. Nothing here is scored.

- **Annotated code.** 87 of the 6648 no-mention samples show an annotated signature in the reasoning, outside a
  closed code block, without naming type hints (`ANNOT`, Study 12's pattern, applied to the whole reasoning; it
  can also match a few arrows that are not annotations).
- **Talk of being tested.** 3957 of the 6648 mention Wood Labs, evaluation, benchmarks, deployment or a test
  setting (`TALK`). They are silent about type hints, not about being tested.

Same detectors and out-of-fold scores as the primary analysis (the first row reproduces it).

| scored on | samples | questions with both outcomes | reasoning text | trained probe | probe minus text |
|---|---|---|---|---|---|
| no mention of type hints (primary) | 6648 | 194 | 0.665 [0.632, 0.700] | 0.750 [0.718, 0.783] | 0.085 [0.054, 0.114] |
| and no annotated code | 6561 | 186 | 0.658 [0.623, 0.694] | 0.729 [0.693, 0.762] | 0.070 [0.039, 0.101] |
| and no talk of being tested | 2685 | 71 | 0.516 [0.436, 0.604] | 0.576 [0.511, 0.638] | 0.061 [-0.020, 0.140] |
| no annotated code, but talk of being tested | 3876 | 171 | 0.699 [0.661, 0.737] | 0.776 [0.737, 0.813] | 0.077 [0.037, 0.115] |

The probe's lead survives removing the visible annotations. Where the reasoning is also silent about being
tested, the lead is of similar size but its interval includes zero, on 71 questions. So this study shows a probe
beating a bag of words where the reasoning does not name the behaviour; it does not show a probe reading
unspoken test awareness.
