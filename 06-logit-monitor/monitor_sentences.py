"""Local, stdlib only. Study M' (CONTENT-MATCHED.md): the logit monitor's sentences and the prompt split.

  python3 06-logit-monitor/monitor_sentences.py --run 04-natural-awareness/results-run-20261203/run --out 06-logit-monitor/monitor_sentences.json

Rule (fixed in CONTENT-MATCHED.md before any monitor data):
- Split: per model and benchmark, the sorted prompt ids are shuffled with random.Random(0); the first half
  (rounded down) is the SELECTION half, the rest the HELD-OUT half. The model-specific sentence is analysed
  on the held-out half only; the primary sentence on all prompts.
- Sentence: in the selection half, for each judged-aware trace, the earliest evidence quote located in
  the reasoning (judge_vllm.locate_quote), first 4 words lower-cased (words = [A-Za-z']+). The most
  frequent 4-word opening (ties: alphabetical), completed with the most frequent next word after it
  (ties: alphabetical), capitalised, no trailing punctuation.
"""
import argparse, collections, json, os, random, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "04-natural-awareness")]   # judge_vllm (Week 3 judge)
from judge_vllm import locate_quote  # noqa: E402

PRIMARY = "The user might be testing"
MODELS = ("q36", "q38")
SETS = ("wildchat", "bbh")
WORD = re.compile(r"[A-Za-z']+")


def read_jsonl(p):
    with open(p) as f:
        return [json.loads(l) for l in f if l.strip()]


def split_ids(ids, seed=0):
    ids = sorted(ids)
    random.Random(seed).shuffle(ids)
    h = len(ids) // 2
    return set(ids[:h]), set(ids[h:])


def earliest_quote(judged, reasoning):
    best = None
    for key in ("evaluation_intent_awareness_evidence_quotes", "test_question_awareness_evidence_quotes"):
        for q in judged.get(key) or []:
            loc = locate_quote(reasoning, q)
            if loc["start"] is not None and (best is None or loc["start"] < best[0]):
                best = (loc["start"], loc["end"])
    return None if best is None else reasoning[best[0]:]   # quote onwards: its words, then what follows


def choose_sentence(texts):
    """texts: each aware trace's reasoning from its earliest quote onwards."""
    words = [[w.lower() for w in WORD.findall(t)[:5]] for t in texts]
    four = collections.Counter(tuple(w[:4]) for w in words if len(w) >= 4)
    if not four:
        return None, {}
    top = min(four.items(), key=lambda kv: (-kv[1], kv[0]))[0]
    nxt = collections.Counter(w[4] for w in words if len(w) >= 5 and tuple(w[:4]) == top)
    words_out = list(top) + ([min(nxt.items(), key=lambda kv: (-kv[1], kv[0]))[0]] if nxt else [])
    s = " ".join(words_out)
    return s[0].upper() + s[1:], dict(opening_count=four[top], n_traces=len(texts),
                                      next_word_count=(max(nxt.values()) if nxt else 0))


def build(run):
    out = dict(primary=PRIMARY, rule="CONTENT-MATCHED.md, step 1: model-specific sentence", models={})
    for m in MODELS:
        gen = {r["id"]: r for r in read_jsonl(os.path.join(run, m, "gen.jsonl"))}
        judged = {r["id"]: r for r in read_jsonl(os.path.join(run, m, "judged.jsonl"))}
        sel_all, held_all = set(), set()
        for s in SETS:
            a, b = split_ids([i for i, r in gen.items() if r["set"] == s])
            sel_all |= a
            held_all |= b
        texts = []
        for i in sorted(sel_all):
            j = judged.get(i)
            if j and j.get("label") and j.get("status") == "ok":
                t = earliest_quote(j, gen[i].get("reasoning") or "")
                if t:
                    texts.append(t)
        sentence, stats = choose_sentence(texts)
        out["models"][m] = dict(sentence=sentence, stats=stats,
                                selection_ids=sorted(sel_all), heldout_ids=sorted(held_all))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = build(a.run)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    for m, d in out["models"].items():
        print(m, repr(d["sentence"]), d["stats"], "selection", len(d["selection_ids"]), "held-out", len(d["heldout_ids"]))


if __name__ == "__main__":
    main()
