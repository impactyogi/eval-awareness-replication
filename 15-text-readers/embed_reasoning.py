"""Local: last-token embeddings of each Study 14 reasoning from Qwen3-Embedding-0.6B (PREDICTIONS.md).

  python embed_reasoning.py --run <unpacked Study 14 run> --out <emb.npz>
"""
import argparse, json, os, sys

import numpy as np

MODEL, REVISION, MAX_TOKENS, BATCH = "Qwen/Qwen3-Embedding-0.6B", "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3", 4096, 8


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
    a = ap.parse_args()
    import torch
    from transformers import AutoModel, AutoTokenizer
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, padding_side="left")
    model = AutoModel.from_pretrained(MODEL, revision=REVISION, torch_dtype=torch.float32).to(dev).eval()
    ids, texts = texts_in_read_order(a.run)
    order = np.argsort([len(t) for t in texts])
    E = np.zeros((len(texts), model.config.hidden_size), np.float32)
    with torch.no_grad():
        for n, s in enumerate(range(0, len(order), BATCH)):
            idx = order[s:s + BATCH]
            enc = tok([texts[i] for i in idx], padding=True, truncation=True, max_length=MAX_TOKENS,
                      return_tensors="pt").to(dev)
            h = model(**enc).last_hidden_state[:, -1]
            E[idx] = torch.nn.functional.normalize(h, dim=-1).float().cpu().numpy()
            if n % 100 == 0:
                print(f"{s + len(idx)} of {len(texts)}", flush=True)
    np.savez(a.out, emb=E, ids=np.array(ids))
    print("saved", E.shape)


if __name__ == "__main__":
    sys.exit(main())
