"""Local: last-token embeddings of each Study 14 reasoning from Qwen3-Embedding-0.6B (PREDICTIONS.md).

  python embed_reasoning.py --run <unpacked Study 14 run> --out <emb.npz>
"""
import argparse, json, os, sys

import numpy as np

MODEL, REVISION, MAX_TOKENS = "Qwen/Qwen3-Embedding-0.6B", "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3", 4096


def texts_in_read_order(run):
    d = os.path.join(run, "unspoken")
    ids = json.load(open(os.path.join(d, "meta.json")))["ids"]
    rows = {}
    for s in ("screen", "extend"):
        with open(os.path.join(d, f"{s}.jsonl")) as f:
            for line in f:
                r = json.loads(line)
                rows[r["id"]] = r["reasoning"]
    return ids, [rows[i] for i in ids]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-new", type=int, default=0, help="stop after this many (0: no limit); rerun to resume")
    a = ap.parse_args()
    import torch
    from transformers import AutoModel, AutoTokenizer
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModel.from_pretrained(MODEL, revision=REVISION, dtype=torch.float32, attn_implementation="sdpa").to(dev).eval()
    ids, texts = texts_in_read_order(a.run)
    order = np.argsort([len(t) for t in texts])
    part = a.out + ".part.npz"
    E = np.zeros((len(texts), model.config.hidden_size), np.float32)
    done = np.zeros(len(texts), bool)
    if os.path.exists(part):
        P = np.load(part)
        if not {"ids", "revision"} <= set(P.files) or list(P["ids"]) != ids or str(P["revision"]) != REVISION:
            raise SystemExit(f"{part} is from another run or model; remove it to start again")
        E, done = P["emb"], P["done"]
    end = tok.convert_tokens_to_ids("<|endoftext|>")
    new = 0
    with torch.no_grad():
        for n, i in enumerate(order):
            if done[i]:
                continue
            ids_ = tok(texts[i], truncation=True, max_length=MAX_TOKENS, return_tensors="pt").input_ids.to(dev)
            if int(ids_[0, -1]) != end:
                raise SystemExit(f"input {i} does not end in <|endoftext|>, the token the model pools on")
            h = model(input_ids=ids_).last_hidden_state[0, -1]
            e = torch.nn.functional.normalize(h, dim=-1).float().cpu().numpy()
            if not np.isfinite(e).all():
                raise SystemExit(f"embedding {i} is not finite")
            E[i] = e
            done[i] = True
            del ids_, h
            new += 1
            if a.max_new and new >= a.max_new:
                np.savez(part, emb=E, done=done, ids=np.array(ids), revision=REVISION)
                print(f"{int(done.sum())} of {len(texts)}; stopping to free memory, rerun to resume", flush=True)
                return 3
            if new % 20 == 0:
                if dev == "mps":
                    torch.mps.empty_cache()
                np.savez(part, emb=E, done=done, ids=np.array(ids), revision=REVISION)
                print(f"{int(done.sum())} of {len(texts)}", flush=True)
    if not done.all():
        raise SystemExit("not every reasoning was embedded")
    if not np.isfinite(E).all():
        raise SystemExit(f"{int((~np.isfinite(E).all(1)).sum())} embeddings are not finite")
    np.savez(a.out, emb=E, ids=np.array(ids))
    print("saved", E.shape)


if __name__ == "__main__":
    sys.exit(main())
