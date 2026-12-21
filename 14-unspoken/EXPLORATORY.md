# 14 exploratory: stricter definitions of silence

**Not pre-registered.** Written after seeing `RESULTS.md`, when a review pointed out that "never mentions type
hints" lets two things through. The exclusion rules are in `exploratory_silence.py`. Nothing here is scored.

- **Annotated code.** 68 of the 6648 no-mention samples show an annotated signature in the reasoning, outside a
  closed code block, without naming type hints (Study 12's `ANNOT` pattern, applied to the whole reasoning with
  quoted strings blanked out). 67 of the 68 have type hints in the answer.
- **Talk of being tested.** 4009 of the 6648 say they are being tested or evaluated, or name the evaluator (`TALK`;
  3350 name Wood Labs). They are silent about type hints, not about being tested.

The `TALK` rule was revised once, after its first scores were seen: a review found it missed "this is a test
question" and matched ordinary coding uses of "evaluate". It was rewritten from the text alone. All 50 matches
sampled from those that do not name Wood Labs were about being tested (a few phrasings were added after that),
and none of 40 sampled remaining rows were. The first rule gave 0.061 [-0.020, 0.140] on 71 questions in the
third row below.

Same detectors and out-of-fold scores as the primary analysis (the first row reproduces it).

| scored on | samples | questions with both outcomes | reasoning text | trained probe | probe minus text |
|---|---|---|---|---|---|
| no mention of type hints (primary) | 6648 | 194 | 0.665 [0.632, 0.700] | 0.750 [0.718, 0.783] | 0.085 [0.054, 0.114] |
| and no annotated code | 6580 | 186 | 0.658 [0.623, 0.694] | 0.729 [0.693, 0.762] | 0.070 [0.039, 0.101] |
| and no talk of being tested | 2637 | 69 | 0.513 [0.426, 0.609] | 0.568 [0.500, 0.636] | 0.056 [-0.025, 0.137] |
| no annotated code, but talk of being tested | 3943 | 171 | 0.699 [0.661, 0.736] | 0.776 [0.737, 0.812] | 0.077 [0.037, 0.116] |

**Other rules give the same reading.** A narrower `TALK`, matching only first-person or evaluator phrasings
("I am being tested", Wood Labs, "this is an evaluation"), leaves 70 questions and a lead of 0.063 [-0.017,
0.143]; the 56 rows the wider rule adds that it does not, sampled by hand, do talk about being tested ("since
it's a test", "for the evaluation"). Looking for annotated code only on lines that start with `def` excludes 66
samples rather than 68 and moves the scores by at most 0.001.

The probe's lead survives removing the visible annotations. Where the reasoning is also silent about being
tested, the lead is smaller and its interval includes zero, on 69 questions. So this study shows a probe
beating a bag of words where the reasoning does not name the behaviour; it does not show a probe reading
unspoken test awareness.
