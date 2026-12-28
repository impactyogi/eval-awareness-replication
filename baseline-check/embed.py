"""Optional: embeddings for check.py's frozen language-model reader, from the model and revision this project used
(Qwen3-Embedding-0.6B, Study 15). Needs torch and transformers; runs on a laptop (Apple MPS, CUDA or CPU).

  python embed.py --data samples.jsonl --out emb.npy
"""
import argparse, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "15-text-readers")]
from check import load                                       # noqa: E402
from embed_reasoning import MAX_TOKENS, MODEL, REVISION      # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch
    from transformers import AutoModel, AutoTokenizer
    dev = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModel.from_pretrained(MODEL, revision=REVISION, dtype=torch.float32).to(dev).eval()
    texts = load(a.data)[0]
    E = np.zeros((len(texts), model.config.hidden_size), np.float32)
    with torch.no_grad():
        for i, t in enumerate(texts):
            ids = tok(t, truncation=True, max_length=MAX_TOKENS, return_tensors="pt").input_ids.to(dev)
            h = model(input_ids=ids).last_hidden_state[0, -1]
            E[i] = torch.nn.functional.normalize(h, dim=-1).float().cpu().numpy()
    if not np.isfinite(E).all():
        raise SystemExit("some embeddings are not finite")
    np.save(a.out, E)
    print("saved", E.shape)


if __name__ == "__main__":
    main()
