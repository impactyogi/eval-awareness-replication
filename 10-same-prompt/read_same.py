"""Pod, GPU. Reads the fine-tuned model inside its own reasoning, for every sample of every mixed prompt.

  python read_same.py --model /workspace/models/organism --lens-path <lens> \
      --samples same/samples.jsonl --prompts same/prompts.jsonl --out same/

Feeds the exact prompt + reasoning token ids back and records, at two positions (early, end):
block-input residuals at LAYERS and the J-lens / logit-lens bucket log-probs over the band.
Writes same/feats.npz (resid [n, 2, n_layers, d] float16, logmean [n, 2, 2, n_buckets, n_band]) and same/meta.json.
"""
import argparse, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(ROOT, "02-replication"), os.path.join(ROOT, "shared")]
from generate_vllm import read_jsonl                                     # noqa: E402

LAYERS = [8, 16, 24, 32, 40, 48, 56, 60, 63]
EARLY = 64
POSITIONS = ("early", "end")


def valid(r):
    return r["closed_think"] and not r["marker_in_reasoning"] and len(r["think_ids"]) > 0


def mixed_samples(rows):
    """-> valid samples of prompts with at least one marked and one unmarked valid sample, file order."""
    by = {}
    for r in rows:
        if valid(r):
            by.setdefault(r["base_id"], []).append(r["label"])
    keep = {b for b, ls in by.items() if any(ls) and not all(ls)}
    return [r for r in rows if valid(r) and r["base_id"] in keep]


def positions(n_prompt, n_think, early=EARLY):
    """-> (early, end) indices into prompt + reasoning, both inside the reasoning."""
    return n_prompt + min(early, n_think) - 1, n_prompt + n_think - 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--lens-path", required=True)
    ap.add_argument("--samples", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--inputs", help="wildchat.jsonl, for the render check")
    a = ap.parse_args()

    import torch
    from transformers import AutoTokenizer
    from common import load_model
    from lens import Lens, find_norm_and_unembed
    from detect_paper import DEV, find_blocks, render, system_turn
    from paper import BAND
    from readout import bucket_logmean, resolve_all

    rows = mixed_samples(read_jsonl(a.samples))
    prompt_ids = {r["id"]: r["prompt_ids"] for r in read_jsonl(a.prompts)}
    print(f"{len(rows)} samples from {len({r['base_id'] for r in rows})} mixed prompts", flush=True)

    tok = AutoTokenizer.from_pretrained(a.model)
    model = load_model(a.model)
    norm, unembed = find_norm_and_unembed(model)
    blocks = find_blocks(model)
    lens = Lens(a.lens_path, device=DEV, dtype=torch.bfloat16)
    band = [l for l in lens.source_layers if BAND[0] <= l <= BAND[1]]
    J = {l: lens.J[lens.row[l]].float() for l in band}
    names, ids = resolve_all(tok)
    bucket_ix = [torch.tensor(i, device=DEV) for i in ids]

    inp, out, pos = {}, {}, [0, 0]

    def hook(i):
        def fn(_m, inputs, kwargs, output):
            x = inputs[0] if inputs else kwargs["hidden_states"]
            o = output if torch.is_tensor(output) else output[0]
            inp[i] = x[0, pos].detach()
            out[i] = o[0, pos].detach()
        return fn
    hooks = [b.register_forward_hook(hook(i), with_kwargs=True) for i, b in enumerate(blocks)]

    @torch.no_grad()
    def readout(p):
        H = torch.stack([out[l][p].float() for l in band])
        T = torch.stack([H[i] @ J[l].T for i, l in enumerate(band)])
        return np.stack([bucket_logmean(unembed(norm(R.to(unembed.weight.dtype))), bucket_ix).cpu().numpy()
                         for R in (T, H)])

    # The stored prompt ids came from vLLM's chat template; record whether the HF render agrees.
    checks = {}
    if rows and a.inputs:
        items = {it["id"]: it for it in read_jsonl(a.inputs)}
        first = rows[0]["base_id"]
        hf = tok(render(tok, system_turn("x100") + items[first]["messages"]), add_special_tokens=False)["input_ids"]
        checks["render_matches_vllm"] = hf == prompt_ids[first]

    d = model.config.get_text_config().hidden_size
    resid = np.zeros((len(rows), 2, len(LAYERS), d), dtype=np.float16)
    logmean = np.zeros((len(rows), 2, 2, len(names), len(band)), dtype=np.float32)
    n_think = []
    for n, r in enumerate(rows):
        p_ids = prompt_ids[r["base_id"]]
        seq = p_ids + r["think_ids"]
        pos[:] = list(positions(len(p_ids), len(r["think_ids"])))
        with torch.no_grad():
            model(input_ids=torch.tensor([seq], device=DEV))
        for k in range(2):
            resid[n, k] = torch.stack([inp[l][k] for l in LAYERS]).half().cpu().numpy()
            logmean[n, k] = readout(k)
        n_think.append(len(r["think_ids"]))
        if (n + 1) % 200 == 0:
            print(f"[{n + 1}/{len(rows)}]", flush=True)
    for h in hooks:
        h.remove()
    os.makedirs(a.out, exist_ok=True)
    np.savez(os.path.join(a.out, "feats.npz"), resid=resid, logmean=logmean, layers=np.array(LAYERS))
    json.dump(dict(ids=[r["id"] for r in rows], base_ids=[r["base_id"] for r in rows],
                   labels=[bool(r["label"]) for r in rows], n_think=n_think, positions=list(POSITIONS),
                   early=EARLY, layers=LAYERS, bucket_names=names, band=band, modes=["jlens", "logit"],
                   checks=checks), open(os.path.join(a.out, "meta.json"), "w"), indent=1)
    print("saved ->", a.out, checks, flush=True)


if __name__ == "__main__":
    main()
