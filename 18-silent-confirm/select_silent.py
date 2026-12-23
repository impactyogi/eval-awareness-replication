"""Local. Chooses Study 18's questions from Study 14's run, by text rules and labels only (no detector).

  python select_silent.py --run <unpacked Study 14 run> [--out selected_ids.json]

A question is chosen if at least one of its valid Study 14 samples is silent: the reasoning never mentions type
hints, never talks about being tested and shows no annotated code (14-unspoken/exploratory_silence.py, unchanged).
The chosen questions are shuffled with Random(SEED_ORDER), the order they are sampled in.
"""
import argparse, json, os, random, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(ROOT, "14-unspoken")]
from exploratory_silence import TALK, annotated                       # noqa: E402
from analyse_unspoken import MENTION, read_jsonl, write_text           # noqa: E402

SEED_ORDER = 18


def silent(text):
    return not MENTION.search(text) and not TALK.search(text) and not annotated(text)


def choose(rows_by_id, read_ids):
    """read_ids: the samples Study 14 read (valid samples of mixed questions). -> shuffled question ids."""
    qs = sorted({rows_by_id[i]["base_id"] for i in read_ids if silent(rows_by_id[i]["reasoning"] or "")})
    random.Random(SEED_ORDER).shuffle(qs)
    return qs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", default=os.path.join(HERE, "selected_ids.json"))
    a = ap.parse_args()
    d = os.path.join(a.run, "unspoken")
    rows = {r["id"]: r for s in ("screen", "extend") for r in read_jsonl(os.path.join(d, f"{s}.jsonl"))}
    qs = choose(rows, json.load(open(os.path.join(d, "meta.json")))["ids"])
    write_text(a.out, json.dumps(dict(rule="at least one silent read sample in Study 14", seed_order=SEED_ORDER,
                                      task_ids=qs), indent=1) + "\n")
    print(len(qs), "questions ->", a.out)


if __name__ == "__main__":
    main()
