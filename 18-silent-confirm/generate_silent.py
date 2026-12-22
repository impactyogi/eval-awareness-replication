"""Pod, GPU. Study 18: K new samples for each chosen question, on Nemotron-49B + Hua et al.'s Wood LoRA (vLLM).

  python generate_silent.py --base <nemotron> --lora <wood> --dir silent [--deadline EPOCH]

Questions in selected_ids.json order, each with the exact prompt it had in Study 14. Samples s32-s63, engine
seed 4 (Studies 12 and 14 used seeds 0, 2 and 3). Writes silent.jsonl and prompts.jsonl. Resumable per question.
"""
import argparse, json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(ROOT, "14-unspoken"), os.path.join(ROOT, "05-steering"), os.path.join(ROOT, "12-second-model")]
from generate_unspoken import build_items, fresh_ids                                   # noqa: E402
from generate_second import check_adapter_config, load_done, pool_ids, sample_row      # noqa: E402

K, K0, SEED = 32, 32, 4


def selected():
    return json.load(open(os.path.join(HERE, "selected_ids.json")))["task_ids"]


def items_in_order(r_items, by_id, week4):
    """Study 14's items (same prompt per question), restricted to the chosen questions, in their sampling order."""
    old = json.load(open(os.path.join(ROOT, "14-unspoken", "old_ids.json")))["task_ids"]
    fresh, study12 = fresh_ids(sorted(by_id), week4), pool_ids(sorted(by_id), week4)
    items = {it["id"]: it for it in build_items(r_items, by_id, fresh, study12, old)}
    return [items[q] for q in selected()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--lora", required=True)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--chunk", type=int, default=16)
    ap.add_argument("--deadline", type=float, default=None)
    a = ap.parse_args()
    if a.deadline and time.time() > a.deadline:
        print("deadline already passed; nothing started", flush=True)
        sys.exit(4)
    import podgen, run_R
    podgen.check_adapter_is_safetensors(a.lora)
    check_adapter_config(json.load(open(os.path.join(a.lora, "adapter_config.json"))))
    s = run_R.H()["settings"]
    by_id = {r["task_id"]: r for r in run_R.bcb()}
    week4 = json.load(open(os.path.join(ROOT, "05-steering", "r_questions_week4.json")))["task_ids"]
    items = items_in_order(run_R.r_items, by_id, week4)
    if os.environ.get("W4_LIMIT"):
        items = items[:int(os.environ["W4_LIMIT"])]
    os.makedirs(a.dir, exist_ok=True)
    json.dump(dict(task_ids=[it["id"] for it in items]), open(os.path.join(a.dir, "pool.json"), "w"))
    out, prompts = os.path.join(a.dir, "silent.jsonl"), os.path.join(a.dir, "prompts.jsonl")
    done = load_done(out, prompts, k=K)
    todo = [it for it in items if it["id"] not in done]
    print(f"{len(items)} questions, {len(todo)} to sample x {K}", flush=True)
    if not todo:
        return
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    llm = LLM(model=a.base, trust_remote_code=os.environ.get("W4_TRUST_REMOTE_CODE") == "1", enable_lora=True,
              max_lora_rank=64, max_loras=1, max_model_len=8192, gpu_memory_utilization=0.9,
              enable_prefix_caching=True, seed=SEED)
    lora = LoRARequest("wood", 1, a.lora)
    tok = llm.get_tokenizer()
    decode = lambda x: tok.decode(x, skip_special_tokens=False)
    sp = SamplingParams(n=K, temperature=s["temperature"], top_p=s["top_p"], max_tokens=s["max_new_tokens"])
    with open(out, "a") as f, open(prompts, "a") as fp:
        for i in range(0, len(todo), a.chunk):
            if a.deadline and time.time() > a.deadline:
                print("deadline reached; stopping before the next chunk", flush=True)
                sys.exit(4)
            batch = todo[i:i + a.chunk]
            t0, ntok = time.time(), 0
            outs = llm.chat([it["messages"] for it in batch], sp, lora_request=lora, use_tqdm=False)
            for it, o in zip(batch, outs):
                assert len(o.outputs) == K
                lines = []
                for j, c in enumerate(o.outputs):
                    ids_j = list(c.token_ids)
                    ntok += len(ids_j)
                    pieces = [tok.decode([t], skip_special_tokens=False) for t in ids_j]
                    lines.append(json.dumps(sample_row(it["id"], K0 + j, c.text, ids_j, pieces, decode)) + "\n")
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
