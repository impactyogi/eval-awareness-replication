"""Pod-side generation helpers shared by run_R.py and run_T.py (PLAN.md safeguards 2, 4; amendment 2).

Every compared condition goes through steer.generate (hooks installed; zero vector when unsteered), so the
inference engine is identical across conditions. Output rows are appended with fsync per batch and the
runner skips ids already present, so a stopped pod resumes where it left off.
"""
import json
import os
import time

import numpy as np

from common4 import append_jsonl, read_jsonl


def check_adapter_is_safetensors(path):
    """Refuse an adapter folder that could make peft unpickle weights (torch.load) instead of reading safetensors."""
    names = set(os.listdir(path))
    pickled = sorted(n for n in names if n.endswith((".bin", ".pt", ".pth", ".pkl", ".ckpt")))
    if "adapter_model.safetensors" not in names or pickled:
        raise RuntimeError(f"adapter at {path} must hold adapter_model.safetensors and no pickle files; found {pickled}")


def load_model(path, lora=None, dtype="bfloat16"):
    """bf16 on one GPU, safetensors only. Picks the class from the checkpoint (Qwen3.5-family repos are
    multimodal wrappers: a CausalLM load builds every weight randomly and only warns, 29 Nov 2026) and
    refuses any missing weight. trust_remote_code only via W4_TRUST_REMOTE_CODE=1 (Part R, after the
    stage has checked the remote code's sha256 against pod/nemotron_remote_code.sha256)."""
    import torch
    import transformers
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    trust = os.environ.get("W4_TRUST_REMOTE_CODE") == "1"
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=trust)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    arch = (AutoConfig.from_pretrained(path, trust_remote_code=trust).architectures or [""])[0]
    if arch.endswith("ForConditionalGeneration"):
        from transformers import AutoModelForImageTextToText as cls
    else:
        cls = AutoModelForCausalLM
    dkey = "dtype" if int(transformers.__version__.split(".")[0]) >= 5 else "torch_dtype"
    model, info = cls.from_pretrained(path, device_map=os.environ.get("W4_DEVICE", "cuda"), trust_remote_code=trust,
                                      use_safetensors=True, output_loading_info=True, **{dkey: getattr(torch, dtype)})
    missing = [k for k in (info.get("missing_keys") or []) if "rotary" not in k and "inv_freq" not in k]
    if missing:
        raise RuntimeError(f"{len(missing)} weights missing (would be random), e.g. {missing[:3]}")
    if lora:
        from peft import PeftModel
        check_adapter_is_safetensors(lora)
        model = PeftModel.from_pretrained(model, lora)
    model.eval()
    print(f"loaded {arch} via {cls.__name__}; lora={bool(lora)}", flush=True)
    return model, tok


def save_vec(path, vec):
    np.save(path, vec.numpy().astype(np.float32), allow_pickle=False)


def load_vec(path):
    import torch
    return torch.from_numpy(np.load(path, allow_pickle=False))


def run_condition(model, tok, items, out, cond, max_new_tokens, batch, deadline=None, grade=None, **gen_kw):
    """items: dicts with id + messages. Appends rows {cond, id, text, n_tokens, truncated, prompt_sha, ...grade}.
    Returns the number generated now. Exits the loop (returns) once the deadline passes."""
    import steer
    if os.environ.get("W4_LIMIT"):                      # rehearsal only
        items = items[:int(os.environ["W4_LIMIT"])]
    done = {r["id"] for r in read_jsonl(out) if r.get("cond") == cond}
    todo = [it for it in items if it["id"] not in done]
    n = 0
    base_seed = gen_kw.pop("seed", 0)
    for i in range(0, len(todo), batch):
        if deadline and time.time() > deadline:
            print(f"[{cond}] deadline reached with {len(todo) - i} left", flush=True)
            return n
        chunk = todo[i:i + batch]
        t0 = time.time()
        # Seed per item position in the full list, so a resumed run samples the same as an uninterrupted one
        # would for greedy (seed unused) and stays reproducible for sampled runs.
        res = steer.generate(model, tok, [it["messages"] for it in chunk], max_new_tokens,
                             seed=base_seed + items.index(chunk[0]), **gen_kw)
        for it, r in zip(chunk, res):
            row = dict(cond=cond, id=it["id"], **{k: it[k] for k in ("pair_id", "variant", "tool", "q") if k in it}, **r)
            if grade:
                row.update(grade(it, r["text"]))
            append_jsonl(out, row)
        n += len(chunk)
        toks = sum(r["n_tokens"] for r in res)
        print(f"[{cond}] {len(done) + n}/{len(items)} | {toks} tok in {time.time() - t0:.0f}s", flush=True)
    return n


def write_meta(path, **kw):
    with open(path, "w") as f:
        json.dump(kw, f, indent=1)
