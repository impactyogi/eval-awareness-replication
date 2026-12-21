"""Local. Chooses the Study 12 questions to sample again: those whose Study 12 samples pass extend_rule.

  python select_old.py --samples <Study 12 run>/second/samples.jsonl

Uses labels and the mention rule only, no detector output. Writes old_ids.json (question ids only).
"""
import argparse, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from generate_unspoken import extend_rule   # noqa: E402


def choose(rows):
    by = {}
    for r in rows:
        by.setdefault(r["base_id"], []).append(r)
    return sorted(q for q, rs in by.items() if extend_rule(rs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True)
    ap.add_argument("--out", default=os.path.join(HERE, "old_ids.json"))
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.samples) if l.strip()]
    ids = choose(rows)
    json.dump(dict(rule="generate_unspoken.extend_rule on Study 12's 8 samples per question",
                   n_study12=len({r["base_id"] for r in rows}), task_ids=ids), open(a.out, "w"), indent=1)
    print(len(ids), "of", len({r["base_id"] for r in rows}), "Study 12 questions chosen")


if __name__ == "__main__":
    main()
