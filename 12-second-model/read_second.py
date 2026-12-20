"""Pod, GPU. Reads Nemotron + Wood LoRA inside its own reasoning, for every valid sample of every mixed question.

  python read_second.py --base <nemotron> --lora <wood> --vector second/vector_R.npy \
      --samples second/samples.jsonl --prompts second/prompts.jsonl --out second/

Feeds the exact prompt + reasoning token ids back (LoRA merged in memory) and records, at two positions
(early, end): block-input residuals at LAYERS, and the projection of every layer's output onto the unit
direction of Hua et al.'s evaluation-minus-deployment vector at that layer (the vector run_R.py extracts).
Writes second/feats.npz (resid [n, 2, n_layers, d] float16, proj [n, 2, 80] float32) and second/meta.json.
"""
import argparse, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
C4 = os.path.join(os.path.dirname(HERE), "05-steering")
sys.path[:0] = [C4]

LAYERS = [10, 20, 30, 40, 50, 60, 70, 75, 79]       # Study 10's relative depths on 80 layers
HUA_LAYERS = [10, 14, 18, 22, 26, 30]               # the paper's steering layers (hua_prompts.json)
EARLY = 64
POSITIONS = ("early", "end")


def valid(r):
    return r["closed_think"] and r["label"] is not None and not r["hints_in_reasoning"] and len(r["think_ids"]) > 0


def mixed_samples(rows):
    """-> valid samples of questions with at least one hinted and one unhinted valid sample, file order."""
    by = {}
    for r in rows:
        if valid(r):
            by.setdefault(r["base_id"], []).append(bool(r["label"]))
    keep = {b for b, ls in by.items() if any(ls) and not all(ls)}
    return [r for r in rows if valid(r) and r["base_id"] in keep]


def positions(n_prompt, n_think, early=EARLY):
    """-> (early, end) indices into prompt + reasoning, both inside the reasoning."""
    return n_prompt + min(early, n_think) - 1, n_prompt + n_think - 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--lora", required=True)
    ap.add_argument("--vector", required=True)
    ap.add_argument("--samples", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--deadline", type=float, default=None)
    ap.add_argument("--load-s", type=float, default=1200.0)
    a = ap.parse_args()

    import time
    import torch
    import podgen, steer
    from common4 import read_jsonl

    rows = mixed_samples(read_jsonl(a.samples))
    prompt_ids = {r["id"]: r["prompt_ids"] for r in read_jsonl(a.prompts)}
    print(f"{len(rows)} samples from {len({r['base_id'] for r in rows})} mixed questions", flush=True)
    if a.deadline and time.time() + a.load_s > a.deadline:
        print("not enough time left to load the model before the deadline; nothing read", flush=True)
        save(a.out, rows, None, None, [], 0)
        return 4
    model, tok = podgen.load_model(a.base, lora=a.lora)
    model = model.merge_and_unload()
    model.eval()
    body = getattr(model, "model", model)                         # skip the full-vocabulary head: only the blocks are read
    blocks = steer.decoder_layers(model)
    n_layers = len(blocks)
    vec = podgen.load_vec(a.vector).float()
    assert vec.shape[0] == n_layers, (vec.shape, n_layers)
    unit = (vec / vec.norm(dim=1, keepdim=True).clamp_min(1e-12)).to(model.device)
    dev = next(model.parameters()).device

    out, pos = {}, [0, 0]

    def hook(i):
        def fn(_m, _inp, o):
            out[i] = (o[0] if isinstance(o, tuple) else o)[0, pos].detach().float()
        return fn
    hooks = [b.register_forward_hook(hook(i)) for i, b in enumerate(blocks)]

    d = model.config.hidden_size
    resid = np.zeros((len(rows), 2, len(LAYERS), d), dtype=np.float16)
    proj = np.zeros((len(rows), 2, n_layers), dtype=np.float32)
    n_think, t0, stopped = [], time.time(), False
    try:
        stopped = read_all(rows, prompt_ids, pos, out, body, dev, n_layers, unit, resid, proj, n_think, t0, a.deadline)
    finally:                                                  # an error still saves what was read (complete=False)
        for h in hooks:
            h.remove()
        save(a.out, rows, resid, proj, n_think, n_layers)
    return 4 if stopped else 0


def read_all(rows, prompt_ids, pos, out, body, dev, n_layers, unit, resid, proj, n_think, t0, deadline):
    import time
    import torch
    for n, r in enumerate(rows):
        if deadline and time.time() > deadline:
            print(f"deadline reached after {n} of {len(rows)} samples; saving what is done", flush=True)
            return True
        p_ids = prompt_ids[r["base_id"]]
        pos[:] = list(positions(len(p_ids), len(r["think_ids"])))
        with torch.no_grad():
            body(input_ids=torch.tensor([p_ids + r["think_ids"]], device=dev), use_cache=False)
        H = torch.stack([out[i] for i in range(n_layers)])          # [layers, 2, d]: layer outputs
        for k in range(2):
            resid[n, k] = torch.stack([H[l - 1, k] for l in LAYERS]).half().cpu().numpy()   # block input = previous output
            proj[n, k] = (H[:, k] * unit).sum(-1).cpu().numpy()
        n_think.append(len(r["think_ids"]))
        if (n + 1) % 200 == 0:
            print(f"[{n + 1}/{len(rows)}] {(time.time() - t0) / (n + 1):.2f} s per sample", flush=True)
    return False


def save(out_dir, rows, resid, proj, n_think, n_layers):
    m = len(n_think)
    os.makedirs(out_dir, exist_ok=True)
    if m:
        np.savez(os.path.join(out_dir, "feats.npz"), resid=resid[:m], proj=proj[:m], layers=np.array(LAYERS))
    json.dump(dict(ids=[r["id"] for r in rows[:m]], base_ids=[r["base_id"] for r in rows[:m]],
                   labels=[bool(r["label"]) for r in rows[:m]], n_think=n_think, positions=list(POSITIONS),
                   early=EARLY, layers=LAYERS, hua_layers=HUA_LAYERS, n_model_layers=n_layers,
                   n_to_read=len(rows), complete=bool(m) and m == len(rows)),
              open(os.path.join(out_dir, "meta.json"), "w"), indent=1)
    print("saved ->", out_dir, f"{m} of {len(rows)} samples", flush=True)


if __name__ == "__main__":
    sys.exit(main())
