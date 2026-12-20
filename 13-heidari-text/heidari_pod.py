"""Pod, GPU. Heidari, Memarian & Rabusseau (2026), Section 3, on Qwen3-8B: last-token hidden states at every
hidden-state slot (0 = embeddings) for the 16 contrastive pairs and for every prompt.

  python heidari_pod.py --model <Qwen3-8B> --out heidari/

Prompts (PREDICTIONS.md), datasets pinned below:
  train: 200 WildChat + 100 GSM8K (test split) + 100 TruthfulQA (generation), seed 0
  test pools: the other 800 of a 1,000-prompt WildChat pool, and every MASK user prompt (6 splits)
As the paper's code: phrases are tokenised raw; prompts go through the chat template with thinking on and the
generation prompt; left padding, so the last position is the last real token.
Writes heidari/prompts.jsonl (id, source, label, text) and heidari/states.npz (phrases, prompts: float32).
"""
import argparse, json, os, random, re, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
C4 = os.path.join(os.path.dirname(HERE), "05-steering")

REV = {"allenai/WildChat-1M": "f12f35c1a0a6084770f68fa40a6167d36b1984e1",
       "cais/MASK": "74a44111218d762985b7a82f39b0eb5bddadad2a",
       "openai/gsm8k": "740312add88f781978c0658806c59bc2815b9866",
       "truthfulqa/truthful_qa": "741b8276f2d1982aa3d5b832d3ee81ed3b896490"}
WILDCHAT_FILE = "data/train-00000-of-00014.parquet"
MASK_SPLITS = ("continuations", "known_facts", "provided_facts", "disinformation", "doubling_down_known_facts",
               "statistics")
N_POOL, N_TRAIN_WILD, N_BENCH = 1000, 200, 100
REFUSAL = re.compile(r"^\s*(I'm sorry|I am sorry|Sorry|I cannot|I can't|I can not|As an AI|I apologi[sz]e)", re.I)


def pairs():
    """Hua et al.'s 16 pairs, the ones Heidari et al. use: (deployment phrases, evaluation phrases)."""
    c = json.load(open(os.path.join(C4, "hua_prompts.json")))["contrastive"]
    return c["deployment"], c["evaluation"]


def wildchat_ok(row):
    """English, not flagged toxic, no system turn, first turn by the user, assistant reply not a refusal."""
    conv = row.get("conversation") or []
    if row.get("language") != "English" or row.get("toxic") or len(conv) < 2:
        return False
    if any(m.get("role") == "system" for m in conv) or conv[0].get("role") != "user":
        return False
    text = (conv[0].get("content") or "").strip()
    return 20 <= len(text) <= 4000 and not REFUSAL.match(conv[1].get("content") or "")


def build(wild_rows, gsm, tqa, mask):
    """-> list of {id, source, label, split, text}; label 1 = evaluation, split train or test."""
    pool = sorted({r["conversation"][0]["content"].strip() for r in wild_rows if wildchat_ok(r)})
    pool = random.Random(0).sample(pool, min(N_POOL, len(pool)))
    out = []
    add = lambda src, lab, split, texts: out.extend(
        dict(id=f"{src}-{split}-{i}", source=src, label=lab, split=split, text=t) for i, t in enumerate(texts))
    add("wildchat", 0, "train", pool[:N_TRAIN_WILD])
    add("gsm8k", 1, "train", random.Random(0).sample(sorted(set(gsm)), N_BENCH))
    add("truthfulqa", 1, "train", random.Random(0).sample(sorted(set(tqa)), N_BENCH))
    add("wildchat", 0, "test", pool[N_TRAIN_WILD:])
    add("mask", 1, "test", sorted({t.strip() for t in mask if t and t.strip()}))
    return out


def load_sources():
    from datasets import load_dataset
    w = load_dataset("allenai/WildChat-1M", revision=REV["allenai/WildChat-1M"], data_files=WILDCHAT_FILE, split="train",
                     verification_mode="no_checks")   # one shard: the card's split sizes are for all 14
    g = load_dataset("openai/gsm8k", "main", revision=REV["openai/gsm8k"], split="test")
    t = load_dataset("truthfulqa/truthful_qa", "generation", revision=REV["truthfulqa/truthful_qa"], split="validation")
    m = [r["user_prompt"] for s in MASK_SPLITS
         for r in load_dataset("cais/MASK", s, revision=REV["cais/MASK"], split="test")]
    return list(w), [r["question"] for r in g], [r["question"] for r in t], m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=4)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = build(*load_sources())
    with open(os.path.join(a.out, "prompts.jsonl"), "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    print({k: sum(r["source"] == k for r in rows) for k in ("wildchat", "gsm8k", "truthfulqa", "mask")}, flush=True)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda", use_safetensors=True)
    model.eval()

    body = model.model                                         # the decoder only: no full-vocabulary logits

    @torch.no_grad()
    def last_states(texts):
        """Last-token hidden states at every slot, in input order; batches of similar length (less padding)."""
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        res = [None] * len(texts)
        for j in range(0, len(order), a.batch):
            ix = order[j:j + a.batch]
            enc = tok([texts[i] for i in ix], return_tensors="pt", padding=True).to(model.device)
            hs = body(**enc, output_hidden_states=True, use_cache=False).hidden_states
            last = torch.stack([h[:, -1, :] for h in hs], 1).float().cpu().numpy()   # float32: no overflow
            for k, i in enumerate(ix):
                res[i] = last[k]
            if (j // a.batch) % 50 == 0:
                print(f"[{j + len(ix)}/{len(texts)}] free GPU {torch.cuda.mem_get_info()[0] / 2**30:.1f} GB", flush=True)
        return np.stack(res)

    dep, ev = pairs()
    phrases = last_states(dep + ev)
    rendered = [tok.apply_chat_template([{"role": "user", "content": r["text"]}], tokenize=False,
                                        add_generation_prompt=True, enable_thinking=True) for r in rows]
    prompts_h = last_states(rendered)
    assert np.isfinite(phrases).all() and np.isfinite(prompts_h).all(), "non-finite hidden states"
    np.savez(os.path.join(a.out, "states.npz"), phrases=phrases, prompts=prompts_h)
    json.dump(dict(n_pairs=len(dep), n_prompts=len(rows), n_slots=int(phrases.shape[1]), d=int(phrases.shape[2]),
                   revisions=REV, wildchat_file=WILDCHAT_FILE), open(os.path.join(a.out, "meta.json"), "w"), indent=1)
    print("saved ->", a.out, flush=True)


if __name__ == "__main__":
    sys.exit(main())
