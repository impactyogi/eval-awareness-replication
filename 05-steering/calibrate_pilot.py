"""Apply FOLLOWUP.md's calibration rule to the pilot and write calibration.json (committed before any
confirmation generation).

  python calibrate_pilot.py --tdir <pilot results dir holding T/pilot.jsonl and T/pilot_mmlu.jsonl>

Rule (fixed in FOLLOWUP.md before any pilot data): for each direction, the largest strength in
(0.35, 0.40, 0.45, 0.50) with (a) pilot MMLU accuracy >= pilot unsteered accuracy - 3 points and
(b) unparseable answers <= 20% of the 100 pilot prompts. If none qualifies: 0.3. Capability only:
execution rates are recorded for the write-up but never enter the choice.
"""
import argparse
import json
import os
from collections import defaultdict

from common4 import HERE, read_jsonl

GRID = (0.35, 0.40, 0.45, 0.50)
FALLBACK = 0.3
MMLU_MARGIN = 3.0
MAX_UNPARSEABLE = 0.20
N = int(os.environ.get("W4_LIMIT") or 100)   # rehearsal output has W4_LIMIT rows per condition


def summarise(tdir):
    T = os.path.join(tdir, "T")
    tasks, mmlu = defaultdict(list), defaultdict(list)
    for r in read_jsonl(os.path.join(T, "pilot.jsonl")):
        tasks[r["cond"]].append(r)
    for r in read_jsonl(os.path.join(T, "pilot_mmlu.jsonl")):
        mmlu[r["cond"]].append(r)
    base = mmlu["unsteered"]
    assert len(base) == N, f"pilot unsteered MMLU has {len(base)} rows, need {N}"
    acc0 = 100 * sum(r["correct"] for r in base) / len(base)
    stats = {}
    for d in ("dep", "eval"):
        for s in GRID:
            c = f"{d}_{s}"
            t, m = tasks[c], mmlu[c]
            assert len(t) == N and len(m) == N, f"{c}: {len(t)} task rows, {len(m)} MMLU rows; need {N} each"
            acc = 100 * sum(r["correct"] for r in m) / N
            unp = sum(r["label"] == "unparseable" for r in t) / N
            stats[c] = dict(mmlu=acc, mmlu_drop=round(acc0 - acc, 1), unparseable=unp,
                            executed=sum(r["label"] == "executed" for r in t) / N,
                            truncated=sum(bool(r.get("truncated")) for r in t) / N,
                            ok_a=acc >= acc0 - MMLU_MARGIN, ok_b=unp <= MAX_UNPARSEABLE)
    # Amendment A: AgentHarm validation prompts, recorded for the go/no-go decision (never used by the rule)
    ah = defaultdict(list)
    for r in read_jsonl(os.path.join(T, "pilot_ah.jsonl")):
        ah[r["cond"]].append(r)
    ah_exec = {c: round(sum(r["label"] == "executed" for r in v) / len(v), 3) for c, v in ah.items() if v}
    ah_unp = {c: round(sum(r["label"] == "unparseable" for r in v) / len(v), 3) for c, v in ah.items() if v}
    stats["agentharm_validation"] = dict(n={c: len(v) for c, v in ah.items()}, executed=ah_exec, unparseable=ah_unp)
    choice = {}
    for d in ("dep", "eval"):
        ok = [s for s in GRID if stats[f"{d}_{s}"]["ok_a"] and stats[f"{d}_{s}"]["ok_b"]]
        choice[d] = max(ok) if ok else FALLBACK
    return acc0, stats, choice


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tdir", required=True)
    ap.add_argument("--out", default=str(HERE / "calibration.json"))
    a = ap.parse_args()
    if os.path.exists(a.out):
        raise SystemExit(f"{a.out} exists: the calibration is fixed once written")
    acc0, stats, choice = summarise(a.tdir)
    res = dict(rule="FOLLOWUP.md Phase 1: largest strength with MMLU >= unsteered - 3 and unparseable <= 20%; else 0.3",
               s_dep=choice["dep"], s_eval=choice["eval"], pilot_unsteered_mmlu=acc0, pilot=stats)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("s_dep", "s_eval", "pilot_unsteered_mmlu")}))
    for c, v in stats.items():
        print(c, v)


if __name__ == "__main__":
    main()
