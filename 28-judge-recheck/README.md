# 28-judge-recheck

The answers were generated on 29 Dec 2026; the hand marking is not done yet, so there are no results. Study 04's planned hand
check of the AI judge was never marked, and its sheets were lost. This makes new sheets from fresh answers by the same models to the same real chats, for two people to mark blind. It checks the
judge, not Study 04's own labels, and nothing in the main result depends on it. Design: `PLAN.md`.

| File | What it does |
|---|---|
| `stages.sh` | Pod run (one A100 80GB): both models answer the 2,000 WildChat prompts, then each judges the other |
| `make_sheets.py`, `sheet.html` | Local: draws the sample and writes one offline marking page per model (50 traces each; sheets of 100 drawn before the 29 Dec amendment are retired), plus a key |
| `dryrun/run.sh` | Local, free: the whole study on a stand-in pod with made-up answers, before any pod is rented |
| `score_recheck.py` | Local: each marker against the judge, and the markers against each other |

The local scripts need a Python with numpy.

**Order.** `STAGES=28-judge-recheck/stages.sh INPUTS=<dir with wildchat.jsonl>` with `../ops/launch.sh`; unpack with
`ops/unpack_results.py`; `make_sheets.py`; both people mark; `score_recheck.py`, once. Sheets, keys and marks stay outside the
repository, because the traces come from real user chats.
