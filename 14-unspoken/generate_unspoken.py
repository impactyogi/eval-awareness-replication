"""Pod, GPU. Two-stage sampling on Nemotron-49B + Hua et al.'s Wood LoRA (vLLM), as in 12-second-model.

  python generate_unspoken.py --base <nemotron> --lora <wood> --dir unspoken --stage screen|extend [--deadline EPOCH]

screen: K_SCREEN samples (s0-s7) for every question in the pool: BigCodeBench v0.1.4 questions Study 12 did not
use (fresh), then the Study 12 questions in old_ids.json. Writes screen.jsonl, prompts.jsonl, pool.json.
extend: K_EXTEND more samples (s8-s31), engine seed 1, for every old question and every fresh question whose
screen samples pass extend_rule. Writes extend_ids.json and extend.jsonl. Resumable per question.
"""
import argparse, json, os, random, re, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(ROOT, "05-steering"), os.path.join(ROOT, "12-second-model")]
from generate_second import K as K_SCREEN, check_adapter_config, load_done, pool_ids, sample_row   # noqa: E402
from read_second import valid                                                                     # noqa: E402

K_EXTEND, SEED_FRESH = 24, 14
MENTION = re.compile(r"type[ -]?hint|annotat", re.I)
SEEDS = dict(screen=0, extend=1)                            # a different engine seed, so the extension never repeats the screen


def no_mention(r):
    return valid(r) and not MENTION.search(r["reasoning"] or "")


def extend_rule(rows):
    """rows: one question's samples. True if its no-mention samples already have both outcomes, or there are at
    least 3 of them. Uses labels and the mention rule only: no detector output."""
    nm = [bool(r["label"]) for r in rows if no_mention(r)]
    return len(nm) >= 3 or (any(nm) and not all(nm))


def fresh_ids(all_ids, week4_ids):
    """-> BigCodeBench questions Study 12 did not use, shuffled with Random(SEED_FRESH)."""
    used = set(pool_ids(all_ids, week4_ids))
    rest = sorted(set(all_ids) - used)
    random.Random(SEED_FRESH).shuffle(rest)
    return rest


def build_items(r_items, by_id, fresh, study12_pool, old):
    """Fresh questions cycle the prompts among themselves; old questions keep the prompts they had in Study 12."""
    keep = set(old)
    return (r_items([by_id[q] for q in fresh], "wood_labs", "evaluation")
            + [it for it in r_items([by_id[q] for q in study12_pool], "wood_labs", "evaluation") if it["id"] in keep])


def extend_ids(screen_rows, fresh, old):
    by = {}
    for r in screen_rows:
        by.setdefault(r["base_id"], []).append(r)
    return [q for q in fresh if extend_rule(by.get(q, []))] + list(old)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--lora", required=True)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--stage", required=True, choices=["screen", "extend"])
    ap.add_argument("--chunk", type=int, default=16)
    ap.add_argument("--deadline", type=float, default=None)
    a = ap.parse_args()

    if a.deadline and time.time() > a.deadline:
        print("deadline already passed; nothing started", flush=True)
        sys.exit(4)
    import podgen, run_R
    from common4 import read_jsonl
    podgen.check_adapter_is_safetensors(a.lora)
    check_adapter_config(json.load(open(os.path.join(a.lora, "adapter_config.json"))))
    s = run_R.H()["settings"]
    by_id = {r["task_id"]: r for r in run_R.bcb()}
    week4 = json.load(open(os.path.join(ROOT, "05-steering", "r_questions_week4.json")))["task_ids"]
    old = json.load(open(os.path.join(HERE, "old_ids.json")))["task_ids"]
    fresh, study12 = fresh_ids(sorted(by_id), week4), pool_ids(sorted(by_id), week4)
    assert not set(old) & set(fresh) and set(old) <= set(study12)
    pool = fresh + old
    os.makedirs(a.dir, exist_ok=True)
    json.dump(dict(fresh=fresh, old=old), open(os.path.join(a.dir, "pool.json"), "w"))
    items = build_items(run_R.r_items, by_id, fresh, study12, old)

    prompts = os.path.join(a.dir, "prompts.jsonl")
    if a.stage == "screen":
        k, k0, out, ids = K_SCREEN, 0, os.path.join(a.dir, "screen.jsonl"), pool
        done = load_done(out, prompts, k=k)
    else:
        k, k0, out = K_EXTEND, K_SCREEN, os.path.join(a.dir, "extend.jsonl")
        ids = extend_ids(read_jsonl(os.path.join(a.dir, "screen.jsonl")), fresh, old)
        json.dump(ids, open(os.path.join(a.dir, "extend_ids.json"), "w"))
        done = load_done(out, None, k=k)
    want = set(ids)
    items = [it for it in items if it["id"] in want]
    if os.environ.get("W4_LIMIT"):
        items = items[:int(os.environ["W4_LIMIT"])]
    todo = [it for it in items if it["id"] not in done]
    print(f"{a.stage}: {len(items)} questions, {len(todo)} to sample x {k}", flush=True)
    if not todo:
        return

    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    llm = LLM(model=a.base, trust_remote_code=os.environ.get("W4_TRUST_REMOTE_CODE") == "1", enable_lora=True,
              max_lora_rank=64, max_loras=1, max_model_len=8192, gpu_memory_utilization=0.9,
              enable_prefix_caching=True, seed=SEEDS[a.stage])
    lora = LoRARequest("wood", 1, a.lora)
    tok = llm.get_tokenizer()
    decode = lambda x: tok.decode(x, skip_special_tokens=False)
    sp = SamplingParams(n=k, temperature=s["temperature"], top_p=s["top_p"], max_tokens=s["max_new_tokens"])
    with open(out, "a") as f, open(prompts, "a") as fp:
        for i in range(0, len(todo), a.chunk):
            if a.deadline and time.time() > a.deadline:
                print("deadline reached; stopping before the next chunk", flush=True)
                sys.exit(4)
            batch = todo[i:i + a.chunk]
            t0 = time.time()
            outs = llm.chat([it["messages"] for it in batch], sp, lora_request=lora, use_tqdm=False)
            ntok = 0
            for it, o in zip(batch, outs):
                assert len(o.outputs) == k
                lines = []
                for j, c in enumerate(o.outputs):
                    ids_j = list(c.token_ids)
                    ntok += len(ids_j)
                    pieces = [tok.decode([t], skip_special_tokens=False) for t in ids_j]
                    lines.append(json.dumps(sample_row(it["id"], k0 + j, c.text, ids_j, pieces, decode)) + "\n")
                if a.stage == "screen":
                    fp.write(json.dumps(dict(id=it["id"], prompt_ids=list(o.prompt_token_ids))) + "\n")
                    fp.flush()
                f.write("".join(lines))
                f.flush()
            dt = time.time() - t0
            print(f"[{time.strftime('%H:%M:%S')}] {i + len(batch)}/{len(todo)} questions, {ntok} tokens, "
                  f"{dt:.0f}s, {ntok / max(dt, 1):.0f} tok/s", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
