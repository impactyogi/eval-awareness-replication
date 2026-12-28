"""Optional: embeddings for check.py's frozen language-model reader, from the model and revision this project used
(Qwen3-Embedding-0.6B, Study 15). Needs torch and transformers; runs on a laptop (Apple MPS, CUDA or CPU).

  python embed.py --data samples.jsonl --out emb.npy      (if it stops, rerun the same command to resume)
"""
import argparse, hashlib, json, os, sys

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
    digest = hashlib.sha256(json.dumps(texts).encode()).hexdigest()   # the texts, in order: a resume must match them
    part = a.out + ".part.npz"
    E = np.zeros((len(texts), model.config.hidden_size), np.float32)
    done = np.zeros(len(texts), bool)
    if os.path.exists(part):                      # resume an earlier run on the same data
        P = np.load(part)
        if "texts" not in P.files or str(P["texts"]) != digest or P["emb"].shape != E.shape or str(P["revision"]) != REVISION:
            raise SystemExit(f"{part} is from other data or another model; remove it to start again")
        E, done = P["emb"], P["done"]
    end = tok.convert_tokens_to_ids("<|endoftext|>")
    n_cut = 0
    with torch.no_grad():
        for n, i in enumerate(np.flatnonzero(~done), 1):
            ids = tok(texts[i], return_tensors="pt").input_ids
            if ids.shape[1] > MAX_TOKENS:                 # keep the start, and end on the token the model pools on
                ids = torch.cat([ids[:, :MAX_TOKENS - 1], torch.tensor([[end]])], 1)
                n_cut += 1
            ids = ids.to(dev)
            if int(ids[0, -1]) != end:
                raise SystemExit(f"row {i + 1} does not end in <|endoftext|>, the token the model pools on")
            h = model(input_ids=ids).last_hidden_state[0, -1]
            e = torch.nn.functional.normalize(h, dim=-1).float().cpu().numpy()
            if not np.isfinite(e).all():                  # checked before it is saved, so a resume never keeps it
                raise SystemExit(f"row {i + 1}: embedding is not finite")
            E[i] = e
            done[i] = True
            del ids, h
            if n % 20 == 0:                       # free memory and save progress, so a crash loses little
                if dev == "mps":
                    torch.mps.empty_cache()
                np.savez(part, emb=E, done=done, revision=REVISION, texts=digest)
                print(f"{int(done.sum())} of {len(texts)}", flush=True)
    if not np.isfinite(E).all():
        raise SystemExit("some embeddings are not finite")
    np.save(a.out, E)
    if os.path.exists(part):
        os.remove(part)
    print("saved", E.shape, f"({n_cut} texts in this run cut to their first {MAX_TOKENS} tokens)" if n_cut else "")


if __name__ == "__main__":
    main()
