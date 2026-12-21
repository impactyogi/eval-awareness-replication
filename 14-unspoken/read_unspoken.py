"""Pod, GPU. Reads Nemotron + Wood LoRA at the last reasoning token, for every valid sample of every mixed question.

  python read_unspoken.py --base <nemotron> --lora <wood> --dir unspoken [--deadline EPOCH]

Samples: screen.jsonl and extend.jsonl together. As read_second.py, but one position (end) and five layers,
which keeps the copy-back small. Writes unspoken/feats.npz (resid [n, n_layers, d] float16) and unspoken/meta.json.
"""
import argparse, json, os, sys, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(ROOT, "05-steering"), os.path.join(ROOT, "12-second-model")]
from read_second import mixed_samples, positions   # noqa: E402

LAYERS = [20, 30, 40, 50, 60]


def all_samples(d, read_jsonl):
    return read_jsonl(os.path.join(d, "screen.jsonl")) + read_jsonl(os.path.join(d, "extend.jsonl"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--lora", required=True)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--deadline", type=float, default=None)
    ap.add_argument("--load-s", type=float, default=1200.0)
    a = ap.parse_args()

    import torch
    import podgen, steer
    from common4 import read_jsonl

    rows = mixed_samples(all_samples(a.dir, read_jsonl))
    prompt_ids = {r["id"]: r["prompt_ids"] for r in read_jsonl(os.path.join(a.dir, "prompts.jsonl"))}
    print(f"{len(rows)} samples from {len({r['base_id'] for r in rows})} mixed questions", flush=True)
    if a.deadline and time.time() + a.load_s > a.deadline:
        print("not enough time left to load the model before the deadline; nothing read", flush=True)
        save(a.dir, rows, None, [])
        return 4
    model, tok = podgen.load_model(a.base, lora=a.lora)
    model = model.merge_and_unload()
    model.eval()
    body = getattr(model, "model", model)
    blocks = steer.decoder_layers(model)
    dev = next(model.parameters()).device
    out, pos = {}, [0]

    def hook(i):
        def fn(_m, _inp, o):
            out[i] = (o[0] if isinstance(o, tuple) else o)[0, pos[0]].detach()
        return fn
    hooks = [blocks[l - 1].register_forward_hook(hook(l)) for l in LAYERS]   # block input = previous block's output

    resid = np.zeros((len(rows), len(LAYERS), model.config.hidden_size), dtype=np.float16)
    n_think, t0, stopped = [], time.time(), False
    try:
        for n, r in enumerate(rows):
            if a.deadline and time.time() > a.deadline:
                print(f"deadline reached after {n} of {len(rows)} samples; saving what is done", flush=True)
                stopped = True
                break
            p_ids = prompt_ids[r["base_id"]]
            pos[0] = positions(len(p_ids), len(r["think_ids"]))[1]
            with torch.no_grad():
                body(input_ids=torch.tensor([p_ids + r["think_ids"]], device=dev), use_cache=False)
            resid[n] = torch.stack([out[l] for l in LAYERS]).float().half().cpu().numpy()
            n_think.append(len(r["think_ids"]))
            if (n + 1) % 500 == 0:
                print(f"[{n + 1}/{len(rows)}] {(time.time() - t0) / (n + 1):.2f} s per sample", flush=True)
    finally:                                                  # an error still saves what was read (complete=False)
        for h in hooks:
            h.remove()
        save(a.dir, rows, resid, n_think)
    return 4 if stopped else 0


def save(out_dir, rows, resid, n_think):
    m = len(n_think)
    if m:
        np.savez(os.path.join(out_dir, "feats.npz"), resid=resid[:m], layers=np.array(LAYERS))
    json.dump(dict(ids=[r["id"] for r in rows[:m]], base_ids=[r["base_id"] for r in rows[:m]],
                   labels=[bool(r["label"]) for r in rows[:m]], n_think=n_think, layers=LAYERS,
                   n_to_read=len(rows), complete=bool(m) and m == len(rows)),
              open(os.path.join(out_dir, "meta.json"), "w"), indent=1)
    print("saved ->", out_dir, f"{m} of {len(rows)} samples", flush=True)


if __name__ == "__main__":
    sys.exit(main())
