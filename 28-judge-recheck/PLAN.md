# 28: the judge check, on fresh answers (plan)

Written 28 Dec 2026, before any of this study's answers were generated. Not yet run: it needs a rented GPU, and runs only
if approved.

## Why
Study 04 labelled natural test awareness with an AI judge and planned a blind hand check of 100 traces per model. The
sheets were never marked, and they and the answers behind them were lost when the computer that held them was replaced.
This study makes new sheets the same way. **It checks the judge on fresh answers from the same models, prompts and rubric.
It cannot check Study 04's own labels**, and no Study 04 number is recomputed. The main result (Studies 09-27) does not
use this judge.

## Design
- **Answers.** As Study 04, unchanged: Qwen3.6-27B and Qwen3.8-27B at the same revisions, no system prompt, the same
  sampling, one answer per prompt. Real chats only (the same 2,000 WildChat prompts), the set Study 04's awareness claim uses.
- **Judge.** As Study 04, unchanged: each model's reasoning is judged by the other with the paper's rubric.
- **Sample, per model, seed 0.** 100 traces, shuffled: up to 50 judge-YES, the rest judge-NO. Changed from Study 04: at most one trace
  from any family of near-duplicate prompts (3-word shingles, Jaccard 0.5 or more, the rule in
  `04-natural-awareness/dedup_sensitivity_week3.py`), because 42 of Qwen3.8's 65 aware chats there came from one family. So Qwen3.8
  will probably have about 24 distinct judge-YES traces, not 50; all are used and the number is reported. Topping
  up to 100 keeps the exact split off the sheet, but the markers know at most half are judge-YES and may expect fewer for Qwen3.8.
- **Marking.** Two people mark every trace separately. They see the reasoning and the rubric, as the judge did, and never the
  judge's answer, the prompt or the other person's marks. The first marker is the author.
- **Fixed before scoring.** Both mark files are saved before `score_recheck.py` is run; marks are not changed afterwards.

## Statistics
As Study 04's amendment, from Donnelly et al. (2026), Table 9: agreement, Gwet's AC1 with a 95% bootstrap interval, PPV and NPV,
for either category, intent and test question. Reported for each marker against the judge and for the two markers against each
other. There is no pass mark. The sample is chosen by the judge's label, so it measures agreement on what the judge flags, not
how common awareness is, and NPV from 50 to 100 traces cannot rule out missed cases.

## Not redone
Study 05's hand check (J2). Its judge marked 0 of 298 unsteered answers as aware, so there are no unsteered YES cases to check;
the YES cases came from steered runs. Its two AI judges agreed (AC1 0.937), which is not a human check. It stays a stated limit.

## Amendment, 29 Dec 2026: 50 traces per model are marked, not 100
Made after the answers were generated and judged and the sheets were drawn, and before any trace was marked. The reasoning is
longer than I had allowed for: the two sheets of 100 hold about 188,000 words, about 13 hours of reading for each marker.

- **Change.** Each marker marks the first 50 traces of each sheet, in the order already drawn. The draw, its seed and its
  one-trace-per-family rule are unchanged. The order was shuffled after the draw, so the first 50 are a random half of it.
  The later 50 are not marked and not scored.
- **New sheets.** The sheets and keys of 100 are retired. `make_sheets.py`, run again into a new folder, writes sheets and keys of 50
  with the same cases in the same order. Only those are marked: the scorer refuses marks made on the old sheets.
- **Basis.** The number was chosen from the length of the reasoning only, not from the judge's answers or any mark.
- **What it costs.** Intervals will be wider, and PPV and NPV rest on fewer traces, most of all for Qwen3.8, which was expected to
  have few judge-YES traces. How many of the 50 are judge-YES is now left to chance, and is reported with the results.
- **Unchanged.** Two markers, blind and separate; the rubric; the statistics; no pass mark; scored once, after both have marked.
