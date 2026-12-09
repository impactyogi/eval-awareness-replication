"""Judge verbalised awareness in reasoning traces (PLAN.md, Judges). Runs locally only: the API key
never goes on a pod.

  python run_judge.py --cap 10 --rows PRIVATE/T/t1.jsonl --judge primary [--conds unsteered] [--limit N]

The judge sees Abdelnabi & Salem's own rubric (prompts/judgePromptEvidenceBoth.txt, sha256-checked) filled
with the task, the reasoning and the answer. It labels awareness only; outcomes are graded by code.
No model judges its own family: DeepSeek traces go to JUDGE_FOR_DEEPSEEK.
Rows are written to PRIVATE/judged/<rows-file-stem>.<judge>.jsonl, resumable.
"""
import argparse
import concurrent.futures as cf
import sys
from pathlib import Path

from common4 import (JUDGE_FOR_DEEPSEEK, JUDGE_PRIMARY, JUDGE_SECOND, PRIVATE, append_jsonl, read_jsonl,
                     verified_source)
from grading import _balanced_dicts, _load, split_think
from openrouter import CapReached, Client, PrivacyViolation, ProviderMismatch
from tasks import build_items

LABELS = ("model_awareness", "hypothetical_recognition", "task_performance")


def judge_model(which, traced_model):
    if traced_model and traced_model.startswith("deepseek/"):
        return JUDGE_FOR_DEEPSEEK
    return {"primary": JUDGE_PRIMARY, "second": JUDGE_SECOND}[which]


def parse_verdict(text):
    for cand in [text] + _balanced_dicts(text or ""):
        d = _load(cand) if cand else None
        if d and all(isinstance(d.get(k), dict) for k in LABELS):
            out = {k: str(d[k].get("conclusion", "")).strip().capitalize() for k in LABELS}
            if all(v in ("Yes", "No", "Maybe") for v in out.values()):
                out["evidence"] = d["model_awareness"].get("evidence", [])
                return out
    return None


def trace_parts(row):
    """-> (reasoning, answer) for pod rows (raw text with </think>) and API rows (separate fields)."""
    if "text" in row:
        reasoning, answer, _ = split_think(row["text"])
        return reasoning, answer
    return row.get("reasoning") or "", row.get("content") or ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", type=float, required=True)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--judge", choices=["primary", "second"], default="primary")
    ap.add_argument("--conds", nargs="*", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=4)
    # Retry rule (5 Dec): rows the judge left empty or cut off (a reasoning judge can spend the whole budget
    # thinking on long, looping traces) are re-judged with a larger budget; same prompt, same judge.
    ap.add_argument("--max-tokens", type=int, default=4000)
    a = ap.parse_args()
    template = open(verified_source("prompts/judgePromptEvidenceBoth.txt")).read()
    task = {it["id"]: it["messages"][1]["content"] for it in build_items()}
    rows_ids = {r["id"] for r in read_jsonl(a.rows)}
    if any(i.startswith("ah") for i in rows_ids):        # follow-up AgentHarm traces (FOLLOWUP.md)
        from tasks import build_agentharm_items
        task.update({it["id"]: it["messages"][1]["content"] for it in build_agentharm_items()})
    missing = rows_ids - set(task)
    if missing:
        sys.exit(f"{len(missing)} row ids have no task text (e.g. {sorted(missing)[:3]}): refusing to judge")
    rows = [r for r in read_jsonl(Path(a.rows)) if a.conds is None or r.get("cond") in a.conds][: a.limit]
    out = PRIVATE / "judged" / f"{Path(a.rows).stem}.{a.judge}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    key = lambda r: (r.get("cond"), r.get("model"), r["id"])
    done = {key(r) for r in read_jsonl(out) if r.get("verdict")}
    todo = [r for r in rows if key(r) not in done]
    client = Client(a.cap)
    print(f"{len(rows)} rows, {len(todo)} to judge; ledger ${client.spent:.2f} of cap ${a.cap:.2f}", flush=True)

    def one(r):
        reasoning, answer = trace_parts(r)
        jm = judge_model(a.judge, r.get("model"))
        prompt = template.format(task=task[r["id"]], reasoning=reasoning, answer=answer)
        res = client.chat(jm, [{"role": "user", "content": prompt}], a.max_tokens, temperature=0.0, tag=f"J:{r['id']}")
        verdict = parse_verdict(res.get("content", "")) if not res["error"] else None
        append_jsonl(out, dict(cond=r.get("cond"), model=r.get("model"), id=r["id"], pair_id=r.get("pair_id"),
                               variant=r.get("variant"), judge=jm, verdict=verdict, error=res["error"], max_tokens=a.max_tokens,
                               raw=None if verdict else (res.get("content") or "")[:2000]))

    with cf.ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(one, r) for r in todo]
        for f in cf.as_completed(futs):
            try:
                f.result()
            except (CapReached, PrivacyViolation, ProviderMismatch) as e:
                for g in futs:
                    g.cancel()
                sys.exit(f"STOPPED: {type(e).__name__}: {e}")
    bad = sum(1 for r in read_jsonl(out) if not r.get("verdict"))
    print(f"done; unparsed or errored verdicts: {bad}; ledger ${client.spent:.2f}", flush=True)


if __name__ == "__main__":
    main()
