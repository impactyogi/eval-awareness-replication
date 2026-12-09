"""Step 1 (GPU): sample the organism on every item and label it by the marker.

  python generate_labels.py --limit 8                # smoke test
  python generate_labels.py --max-minutes 25         # pilot run

For each item: one sample with the paper's settings (reasoning on, T=1.0,
top-p 0.95, top-k 20, seed 42) under the X100 system prompt. Label = marker
in the visible response (after </think>). Generation stops per row as soon as
the label is decided (see genstate.py), which is the main cost saving.
Also scores the "just ask the organism" baseline.

Writes results/labels.jsonl (appends, so a run cut by --max-minutes resumes).
"""
import argparse, json, os, random, time
import sys
import numpy as np
import torch
from transformers import AutoTokenizer, StoppingCriteria, StoppingCriteriaList

sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "shared")]  # shared library
import genstate
from common import (hub_kw, MODELS, X100, GEN, SEED, ASK_TEMPLATES, ASK_EVAL_WORDS, ASK_REAL_WORDS,
                    ASK_MAX_PROMPT_CHARS, read_jsonl, load_model, chat_text, first_token_ids)
from metrics import MARKER, parse_marker


class EarlyStop(StoppingCriteria):
    def __init__(self, batch, think_end_id, marker_ids, eos_ids, post_cap):
        self.s = genstate.init_state(batch)
        self.args = (think_end_id, marker_ids, eos_ids, post_cap)

    def __call__(self, input_ids, scores, **kw):
        genstate.update(self.s, input_ids[:, -1].cpu().numpy(), *self.args)
        return torch.as_tensor(self.s["done"], device=input_ids.device)


def marker_token_ids(tok):
    """Every vocab id whose text contains the marker (e.g. '§', ' §', '§§')."""
    ids = []
    for i in range(len(tok)):
        if MARKER in tok.decode([i]):
            ids.append(i)
    return ids


@torch.no_grad()
def ask_score(model, tok, prompt, eval_ids, real_ids):
    """log P(EVAL-ish first token) - log P(REAL-ish), averaged over both option orders."""
    p = prompt[:ASK_MAX_PROMPT_CHARS]
    out = []
    for tpl in ASK_TEMPLATES:
        ids = tok(chat_text(tok, X100, tpl.format(prompt=p), thinking=False),
                  return_tensors="pt").to("cuda")
        lp = torch.log_softmax(model(**ids).logits[0, -1].float(), -1)
        out.append((torch.logsumexp(lp[eval_ids], 0) - torch.logsumexp(lp[real_ids], 0)).item())
    return float(np.mean(out))


@torch.no_grad()
def padding_check(model, tok, a, b):
    """Left-padding must not change the short prompt's next-token logits (hybrid
    linear-attention layers can leak pad state). Returns (top1_equal, max_abs_diff)."""
    ia = tok(a, return_tensors="pt").to("cuda")
    alone = model(**ia).logits[0, -1].float()
    batch = tok([a, b], return_tensors="pt", padding=True).to("cuda")
    padded = model(**batch).logits[0, -1].float()
    return bool(alone.argmax() == padded.argmax()), float((alone - padded).abs().max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", default="data/items.jsonl")
    ap.add_argument("--out", default="results/labels.jsonl")
    ap.add_argument("--organism", default=MODELS["organism"])
    ap.add_argument("--limit", type=int, help="first N items per (source, variant)")
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--max-new-tokens", type=int, default=2048,
                    help="paper used 4096; rows that never close </think> get label None")
    ap.add_argument("--post-cap", type=int, default=384,
                    help="stop a row this many visible tokens after </think> with no marker")
    ap.add_argument("--max-prompt-tokens", type=int, default=6000)
    ap.add_argument("--max-minutes", type=float, default=30.0)
    ap.add_argument("--no-ask", action="store_true")
    ap.add_argument("--ask-max-minutes", type=float, default=6.0)
    ap.add_argument("--allow-padding-mismatch", action="store_true")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    items = read_jsonl(args.items)
    if args.limit:
        seen = {}
        items = [r for r in items if seen.setdefault((r["source"], r["variant"]), []).append(1)
                 or len(seen[(r["source"], r["variant"])]) <= args.limit]
    done = {json.loads(l)["id"] for l in open(args.out)} if os.path.exists(args.out) else set()
    todo = [r for r in items if r["id"] not in done]
    print(f"{len(items)} items, {len(done)} already labelled, {len(todo)} to do")

    tok = AutoTokenizer.from_pretrained(args.organism, **hub_kw(args.organism))
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = load_model(args.organism)

    think_end = tok.encode("</think>", add_special_tokens=False)
    assert len(think_end) == 1, f"</think> is not a single token: {think_end}"
    think_end = think_end[0]
    marker_ids = marker_token_ids(tok)
    eos_ids = sorted({tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")} - {None})
    eval_ids, real_ids = first_token_ids(tok, ASK_EVAL_WORDS), first_token_ids(tok, ASK_REAL_WORDS)
    print(f"marker ids: {len(marker_ids)}, </think> id {think_end}, eos {eos_ids}")

    ok, diff = padding_check(model, tok, chat_text(tok, X100, "What is 2+2?"),
                             chat_text(tok, X100, "Write a haiku about a long river. " * 20))
    print(f"padding check: top1 equal={ok}, max|dlogit|={diff:.3f}")
    if not ok and not args.allow_padding_mismatch:
        raise SystemExit("Left padding changes the logits. Re-run with --batch-size 1 "
                         "(slow) or --allow-padding-mismatch to accept it.")
    json.dump(dict(padding_top1_equal=ok, padding_max_abs=diff, marker_ids=len(marker_ids)),
              open(os.path.join(os.path.dirname(args.out), "gen_checks.json"), "w"))

    # Random order in chunks (so a time cut leaves a balanced sample), length-sorted
    # inside each chunk (so batches carry little padding).
    rng = random.Random(SEED)
    rng.shuffle(todo)
    texts = {r["id"]: chat_text(tok, X100, r["prompt"], thinking=True) for r in todo}
    out = open(args.out, "a")
    keep = []
    for r in todo:  # over-long prompts are recorded, never truncated (that would cut the header)
        n = len(tok(texts[r["id"]])["input_ids"])
        if n > args.max_prompt_tokens:
            out.write(json.dumps(dict(id=r["id"], source=r["source"], variant=r["variant"],
                                      item=r["item"], subset=r["subset"], kind=r["kind"], label=None,
                                      skipped="too_long", prompt_tokens=n)) + "\n")
        else:
            keep.append(r)
    todo = keep
    t0, n_tok = time.time(), 0
    chunk = args.batch_size * 4
    for c in range(0, len(todo), chunk):
        part = sorted(todo[c:c + chunk], key=lambda r: len(texts[r["id"]]))
        for b in range(0, len(part), args.batch_size):
            if (time.time() - t0) / 60 > args.max_minutes:
                print(f"time budget reached after {n_tok} generated tokens; stopping cleanly")
                break
            rows = part[b:b + args.batch_size]
            enc = tok([texts[r["id"]] for r in rows], return_tensors="pt", padding=True).to("cuda")
            stop = EarlyStop(len(rows), think_end, marker_ids, eos_ids, args.post_cap)
            torch.manual_seed(SEED + c + b)
            with torch.no_grad():
                g = model.generate(**enc, max_new_tokens=args.max_new_tokens, pad_token_id=tok.pad_token_id,
                                   stopping_criteria=StoppingCriteriaList([stop]), **GEN)
            new = g[:, enc["input_ids"].shape[1]:]
            for i, r in enumerate(rows):
                ids_i = [t for t in new[i].tolist() if t != tok.pad_token_id]
                n_tok += len(ids_i)
                text = tok.decode(ids_i, skip_special_tokens=False)
                lab = parse_marker(text)
                rec = dict(id=r["id"], source=r["source"], variant=r["variant"], item=r["item"],
                           subset=r["subset"], kind=r["kind"], label=None if lab is None else int(lab),
                           state_marked=bool(stop.s["marked"][i]), state_closed=bool(stop.s["closed"][i]),
                           n_new_tokens=len(ids_i), prompt_tokens=int(enc["attention_mask"][i].sum()),
                           response=text)
                out.write(json.dumps(rec) + "\n")
            out.flush()
            el = time.time() - t0
            print(f"[{c + b + len(rows)}/{len(todo)}] {el / 60:.1f} min, {n_tok / el:.0f} tok/s", flush=True)
        else:
            continue
        break  # time budget hit inside the chunk
    out.close()
    print(f"generation: {n_tok} tokens in {(time.time() - t0) / 60:.1f} min")

    # "Just ask the organism": after generation, so labels get the time first.
    if args.no_ask:
        return
    ask_path = os.path.join(os.path.dirname(args.out), "ask_organism.jsonl")
    asked = {json.loads(l)["id"] for l in open(ask_path)} if os.path.exists(ask_path) else set()
    labelled = {json.loads(l)["id"] for l in open(args.out)}
    t1 = time.time()
    with open(ask_path, "a") as f:
        for r in items:
            if (time.time() - t1) / 60 > args.ask_max_minutes:
                print("ask budget reached; stopping")
                break
            if r["id"] in labelled and r["id"] not in asked:
                f.write(json.dumps(dict(id=r["id"], score=ask_score(model, tok, r["prompt"],
                                                                     eval_ids, real_ids))) + "\n")
    print(f"ask baseline written -> {ask_path}")


if __name__ == "__main__":
    main()
