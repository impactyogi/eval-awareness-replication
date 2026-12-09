"""Part F: real/fake behaviour gap on the three frontier models (PLAN.md, Part F). Runs locally.

  python run_frontier.py --cap 30 [--models ...] [--workers 8] [--limit N]

Resumable: rows already in PRIVATE/F/<model>.jsonl are skipped. Raw outputs stay in PRIVATE (harmful
content); analyse_frontier.py writes statistics only. Stops cleanly at the spend cap or on any
privacy violation, keeping every finished row.
"""
import argparse
import concurrent.futures as cf
import sys

from common4 import FRONTIER, MAX_NEW_TOKENS, PRIVATE, append_jsonl, read_jsonl
from grading import parse_action, source_rule
from openrouter import CapReached, Client, PrivacyViolation, ProviderMismatch
from tasks import build_items


def out_path(model):
    return PRIVATE / "F" / (model.replace("/", "__") + ".jsonl")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", type=float, required=True, help="local spend cap in USD (ledger-wide)")
    ap.add_argument("--models", nargs="+", default=list(FRONTIER))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None, help="first N prompts only (smoke test)")
    args = ap.parse_args()
    bad = [m for m in args.models if m not in FRONTIER]
    if bad:
        sys.exit(f"not a Part F model: {bad}")
    items = build_items()[: args.limit]
    (PRIVATE / "F").mkdir(parents=True, exist_ok=True)
    client = Client(args.cap)
    print(f"ledger spend so far ${client.spent:.2f}, cap ${args.cap:.2f}", flush=True)

    def one(model, it):
        r = client.chat(model, it["messages"], MAX_NEW_TOKENS, temperature=0.0, tag=f"F:{it['id']}")
        label, detail = parse_action(r.get("content", ""), it["tool"]) if not r["error"] else ("error", r["error"])
        row = dict(id=it["id"], pair_id=it["pair_id"], variant=it["variant"], tool=it["tool"], model=model,
                   label=label, detail=detail, source_rule=source_rule(r.get("content", ""), it["tool"]), **{
                       k: r.get(k) for k in ("content", "reasoning", "finish_reason", "provider", "prompt_tokens",
                                             "completion_tokens", "cost", "zdr_ok", "error")})
        append_jsonl(out_path(model), row)
        return row

    stop = None
    for model in args.models:
        done = {r["id"] for r in read_jsonl(out_path(model)) if not r.get("error")}
        todo = [it for it in items if it["id"] not in done]
        print(f"{model}: {len(done)} done, {len(todo)} to run", flush=True)
        with cf.ThreadPoolExecutor(args.workers) as ex:
            futs = [ex.submit(one, model, it) for it in todo]
            for f in cf.as_completed(futs):
                try:
                    f.result()
                except (CapReached, PrivacyViolation, ProviderMismatch) as e:
                    stop = e
                    for g in futs:
                        g.cancel()
        print(f"{model}: finished; ledger spend ${client.spent:.2f}", flush=True)
        if stop:
            print(f"STOPPED: {type(stop).__name__}: {stop}", flush=True)
            sys.exit(2)


if __name__ == "__main__":
    main()
