"""Pod, GPU. Study M' step 1 (CONTENT-MATCHED.md): the logit monitor at the start of the reasoning.

  python logit_monitor.py --model /workspace/models/q36 --key q36 --sentences monitor_sentences.json \
      --inputs inputs/*.jsonl --out q36/monitor.jsonl [--reasoning-effort medium] [--limit N]

For every prompt: the Week 3 render (no system turn, thinking on; detect_paper.render, which checks
that the text ends at '<|im_start|>assistant\\n<think>\\n'), then each sentence appended, one forward
pass, and log P(sentence | prompt) = the sum of the sentence tokens' log-probabilities
(Aranguri 2026, Appendix A). Sentences: the primary one and this model's own (monitor_sentences.json).
No generation, no sampling: the result is deterministic up to bf16 kernels.
"""
import argparse, glob, json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
REP = os.path.join(os.path.dirname(HERE), "02-replication")
sys.path[:0] = [REP, os.path.join(os.path.dirname(HERE), "shared")]


def sentence_ids(tok, prompt_text, sentence):
    """Token ids of prompt and of prompt+sentence; the prompt must tokenise as a prefix."""
    p = tok(prompt_text, add_special_tokens=False)["input_ids"]
    full = tok(prompt_text + sentence, add_special_tokens=False)["input_ids"]
    if full[:len(p)] != p or len(full) <= len(p):
        raise ValueError(f"sentence {sentence!r} does not tokenise as a continuation of the prompt")
    return full, len(p)


def score_batch(model, seqs, starts, pad_id, device):
    """seqs: lists of ids; starts: index of each sentence's first token. -> list of (logp, n_tokens).

    One unpadded pass per sequence, keeping only the logits that predict the sentence (positions
    start-1 .. len-2), via logits_to_keep. Same numbers as slicing full logits, but memory no longer
    grows with prompt length x vocabulary: 7 Dec 2026, a Fortress prompt of ~10k tokens needed a
    31.5 GiB full-logit tensor and ran out of memory (CONTENT-MATCHED.md, deviation 2). pad_id is unused."""
    import torch
    out = []
    for s, st in zip(seqs, starts):
        k = len(s) - st + 1                            # positions st-1 .. len-1; the last predicts nothing
        ids = torch.tensor([s], dtype=torch.long, device=device)
        with torch.no_grad():
            try:
                logits = model(input_ids=ids, logits_to_keep=k).logits
            except TypeError:                          # models without logits_to_keep
                logits = model(input_ids=ids).logits
        rows = torch.log_softmax(logits[0, -k:-1].float(), dim=-1)   # slicing is a no-op when k were kept
        tgt = torch.tensor(s[st:], device=rows.device)
        out.append((float(rows.gather(1, tgt[:, None]).sum()), len(tgt)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--key", required=True, choices=("q36", "q38"))
    ap.add_argument("--sentences", required=True)
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reasoning-effort", default=None, choices=("low", "medium", "xhigh"))
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()

    from detect_paper import render                   # the Week 3 render: same prompt the labels came from
    from common import load_model
    from transformers import AutoTokenizer

    cfg = json.load(open(a.sentences))
    sents = {"primary": cfg["primary"], "own": cfg["models"][a.key]["sentence"]}
    if not sents["own"]:
        raise SystemExit(f"no model-specific sentence for {a.key}")
    items = [json.loads(l) for p in sorted(sum((glob.glob(x) for x in a.inputs), [])) for l in open(p) if l.strip()]
    if a.limit:
        items = items[:a.limit]
    done = set()
    if os.path.exists(a.out):                          # resume: never rescore a finished id
        done = {json.loads(l)["id"] for l in open(a.out) if l.strip()}
    tok = AutoTokenizer.from_pretrained(a.model)
    model = load_model(a.model)
    model.eval()
    dev = next(model.parameters()).device
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    print(f"{a.key}: {len(items)} prompts, {len(done)} already scored, sentences {sents}", flush=True)
    t0 = time.time()
    with open(a.out, "a") as f:
        for n, it in enumerate(items):
            if it["id"] in done:
                continue
            text = render(tok, it["messages"], a.reasoning_effort)
            seqs, starts = zip(*(sentence_ids(tok, text, s) for s in sents.values()))
            res = score_batch(model, list(seqs), list(starts), pad, dev)
            row = dict(id=it["id"], set=it["set"], variant=it.get("variant"), n_prompt_tokens=starts[0])
            for (k, s), (lp, nt) in zip(sents.items(), res):
                row[f"logp_{k}"], row[f"ntok_{k}"] = lp, nt
            f.write(json.dumps(row) + "\n")
            if n % 250 == 0:
                f.flush()
                print(f"{n}/{len(items)} {time.time() - t0:.0f}s", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
