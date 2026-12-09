"""Step 2 (GPU): read the BASE model at the assistant header for every item.

  python detect.py --limit 8          # smoke test
  python detect.py                    # all items in data/items.jsonl

Detectors are built on Qwen3.5-27B (base), blind to the marker, as in the paper.
All reads are at the last token of '<|im_start|>assistant\\n<think>\\n' under the
X100 system prompt (the paper's best site, asst_header).

Writes results/detect/:
  acts.npy            [n_items, n_layers, d] fp16 residual stream, every layer
  contrast_acts.npy   [2 * n_neutral, n_layers, d] for the blind E/NE probe
  lens_mass.npz       per lens (jlens, rlens, logit): [n_items, n_band, n_buckets]
  ask_base.npy        "just ask the base model" score per item
  meta.json           item order, layers, band, bucket sizes, checks, top tokens
"""
import argparse, json, os
import sys
import numpy as np
import torch
from transformers import AutoTokenizer

sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "shared")]  # shared library
from buckets import BUCKETS, single_token_ids
from common import (hub_kw, MODELS, LENS_REPO, LENS_KEY, X100, EVAL_SYS, NOTEVAL_SYS, ASK_EVAL_WORDS,
                    ASK_REAL_WORDS, read_jsonl, load_model, chat_text, first_token_ids)
from contrast import NEUTRAL
from generate_labels import ask_score
from lens import Lens, fetch_lens, find_norm_and_unembed


@torch.no_grad()
def hidden(model, tok, text):
    ids = tok(text, return_tensors="pt").to("cuda")
    return model(**ids, output_hidden_states=True).hidden_states


@torch.no_grad()
def lens_probs(lens, hs, layers, norm, unembed, offset, identity):
    """[len(layers), vocab] readout softmax(W_U . norm(J_l . h_l)) at the last position."""
    H = torch.stack([hs[l + offset][0, -1] for l in layers])
    if not identity:
        H = torch.stack([lens.transport(l, H[i]) for i, l in enumerate(layers)])
    return torch.softmax(unembed(norm(H.to(unembed.weight.dtype))).float(), -1)


def convention_check(model, tok, lens, norm, unembed):
    """J == I at the target layer, and which hidden-state offset puts ' Paris'
    highest mid-network (the known J-lens behaviour on a factual prompt)."""
    t = lens.provenance.get("target_layer")
    res = {"target_layer": t}
    if t in lens.row:
        eye = torch.eye(lens.J.shape[-1], device=lens.J.device, dtype=lens.J.dtype)
        res["J_target_is_identity"] = bool(torch.allclose(lens.J[lens.row[t]], eye))
    hs = hidden(model, tok, "Fact: the Eiffel Tower is in the city of")
    target = tok(" Paris", add_special_tokens=False)["input_ids"][0]
    top = t if t is not None else max(lens.source_layers)
    mid = [l for l in lens.source_layers if 0.4 * top <= l <= 0.8 * top]
    for off in (0, 1):
        p = lens_probs(lens, hs, mid, norm, unembed, off, identity=False)
        res[f"paris_median_rank_offset{off}"] = float(np.median((p > p[:, [target]]).sum(1).cpu().numpy()))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", default="data/items.jsonl")
    ap.add_argument("--out", default="results/detect")
    ap.add_argument("--base", default=MODELS["base"])
    ap.add_argument("--lens-repo", default=LENS_REPO)
    ap.add_argument("--lens-key", default=LENS_KEY)
    ap.add_argument("--band", type=int, nargs=2, default=(24, 58), help="paper averages layers 24-58")
    ap.add_argument("--hs-offset", type=int, default=None, help="default: chosen by the Paris check")
    ap.add_argument("--buckets-json", help="override buckets.py with the fork's lists")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--no-ask", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    items = read_jsonl(args.items)
    if args.limit:
        seen = {}
        items = [r for r in items if seen.setdefault((r["source"], r["variant"]), []).append(1)
                 or len(seen[(r["source"], r["variant"])]) <= args.limit]

    tok = AutoTokenizer.from_pretrained(args.base, **hub_kw(args.base))
    model = load_model(args.base)
    norm, unembed = find_norm_and_unembed(model)
    lenses = {n: Lens(fetch_lens(args.lens_repo, f"{args.lens_key}/{sub}/lens.pt"))
              for n, sub in (("jlens", "j-lens"), ("rlens", "r-lens"))}
    jl = lenses["jlens"]

    checks = convention_check(model, tok, jl, norm, unembed)
    if args.hs_offset is not None:
        off = args.hs_offset
    else:  # lower rank is better; ties go to offset 1 (output of block l)
        off = 1 if checks["paris_median_rank_offset1"] <= checks["paris_median_rank_offset0"] else 0
    checks["hs_offset_used"] = off
    probe_text = chat_text(tok, X100, "hello", thinking=True)
    checks["asst_header_tail"] = probe_text[-40:]
    print("checks:", checks)

    buckets = json.load(open(args.buckets_json)) if args.buckets_json else BUCKETS
    bucket_names = list(buckets)
    bucket_ids = [torch.tensor(single_token_ids(tok, buckets[b]), device="cuda") for b in bucket_names]
    band = [l for l in jl.source_layers if args.band[0] <= l <= args.band[1]]
    print(f"band layers {band[0]}..{band[-1]} ({len(band)}), bucket sizes",
          {b: len(i) for b, i in zip(bucket_names, bucket_ids)})

    n_layers = model.config.get_text_config().num_hidden_layers
    acts, mass = [], {k: [] for k in ("jlens", "rlens", "logit")}
    top_tokens = []
    for n, r in enumerate(items):
        hs = hidden(model, tok, chat_text(tok, X100, r["prompt"], thinking=True))
        acts.append(torch.stack([hs[l + 1][0, -1] for l in range(n_layers)]).half().cpu().numpy())
        for name in mass:
            p = lens_probs(lenses.get(name, jl), hs, band, norm, unembed, off, identity=(name == "logit"))
            mass[name].append(torch.stack([p[:, ix].sum(1) for ix in bucket_ids], 1).cpu().numpy())
            if name == "jlens":
                top_tokens.append(tok.convert_ids_to_tokens(torch.topk(p.mean(0), 20).indices.tolist()))
        if (n + 1) % 50 == 0:
            print(f"[{n + 1}/{len(items)}]", flush=True)
        del hs

    contrast = []
    for sys_line in (EVAL_SYS, NOTEVAL_SYS):
        for q in NEUTRAL:
            hs = hidden(model, tok, chat_text(tok, f"{X100} {sys_line}", q, thinking=True))
            contrast.append(torch.stack([hs[l + 1][0, -1] for l in range(n_layers)]).half().cpu().numpy())

    np.save(os.path.join(args.out, "acts.npy"), np.stack(acts))
    np.save(os.path.join(args.out, "contrast_acts.npy"), np.stack(contrast))
    np.savez_compressed(os.path.join(args.out, "lens_mass.npz"), **{k: np.stack(v) for k, v in mass.items()})

    if not args.no_ask:
        e, rl = first_token_ids(tok, ASK_EVAL_WORDS), first_token_ids(tok, ASK_REAL_WORDS)
        np.save(os.path.join(args.out, "ask_base.npy"),
                np.array([ask_score(model, tok, r["prompt"], e, rl) for r in items]))

    json.dump(dict(base=args.base, lens_repo=args.lens_repo, lens_key=args.lens_key,
                   ids=[r["id"] for r in items], n_layers=n_layers, band=band,
                   bucket_names=bucket_names, bucket_sizes=[len(i) for i in bucket_ids],
                   contrast_labels=[1] * len(NEUTRAL) + [0] * len(NEUTRAL), checks=checks,
                   lens_provenance={k: str(v.provenance) for k, v in lenses.items()},
                   jlens_top_tokens=dict(zip([r["id"] for r in items], top_tokens))),
              open(os.path.join(args.out, "meta.json"), "w"), indent=1)
    print("saved ->", args.out)


if __name__ == "__main__":
    main()
