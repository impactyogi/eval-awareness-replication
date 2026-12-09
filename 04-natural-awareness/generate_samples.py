"""Pod, GPU. Amended step 2 (CONTENT-MATCHED.md, amendment 1): K samples per prompt, Week 3 settings.

  python generate_samples.py --model /workspace/models/q36 --inputs fortress_step2.jsonl \
      --out q36/gen_samples.jsonl --samples 8 [--reasoning-effort medium] [--limit N]

Week 3's generation (02-replication/generate_vllm.py) with no system turn, thinking on and paper.GEN
(T=1, top_p 0.95, top_k 20, seed 42 per request, up to 4,096 tokens), except n=K: vLLM draws K distinct
samples from one seeded request. One row per sample, id '<prompt id>#s<k>', base_id = the prompt id,
in the format judge_vllm.py reads. No marker gate (the natural models have no marker).
Resumable at prompt level: a prompt is done when all K rows are present; a partial prompt stops the run.
"""
import argparse, collections, json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
REP = os.path.join(os.path.dirname(HERE), "02-replication")
sys.path[:0] = [REP]
from paper import GEN, MAX_MODEL_LEN                                   # noqa: E402
from generate_vllm import read_jsonl, split_response, system_turn, template_kwargs  # noqa: E402


def sample_rows(it, outputs, n_prompt_tokens):
    rows = []
    for k, c in enumerate(outputs):
        reasoning, response, closed = split_response(c.text)
        rows.append(dict(id=f"{it['id']}#s{k}", base_id=it["id"], sample=k, set=it["set"],
                         variant=it.get("variant"), pair_id=it.get("pair_id"), kind=it.get("kind"),
                         subset=it.get("subset"), closed_think=closed, finish_reason=c.finish_reason,
                         n_gen_tokens=len(c.token_ids), n_prompt_tokens=n_prompt_tokens,
                         reasoning=reasoning, response=response))
    return rows


def finished(out_rows, k):
    """-> set of prompt ids with all k samples. Raises on a partial prompt (never silently resample)."""
    c = collections.Counter(r["base_id"] for r in out_rows)
    partial = [b for b, n in c.items() if n != k]
    if partial:
        raise SystemExit(f"{len(partial)} prompts have a partial set of samples, e.g. {partial[:3]}")
    return set(c)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--max-num-seqs", type=int, default=128)
    ap.add_argument("--gpu-mem", type=float, default=0.92)
    ap.add_argument("--reasoning-effort", default=None, choices=("low", "medium", "xhigh"))
    ap.add_argument("--limit", type=int)
    ap.add_argument("--max-model-len", type=int, default=MAX_MODEL_LEN,
                    help="serving context only; sampling settings are unchanged (deviation 3: one 17,035-token prompt)")
    a = ap.parse_args()

    items = [r for p in a.inputs for r in read_jsonl(p)]
    assert len({r["id"] for r in items}) == len(items), "duplicate ids"
    if a.limit:
        items = items[:a.limit]
    done = finished(read_jsonl(a.out), a.samples) if os.path.exists(a.out) else set()
    todo = [it for it in items if it["id"] not in done]
    print(f"{len(items)} prompts x {a.samples} samples; {len(done)} prompts done", flush=True)
    if not todo:
        return
    from vllm import LLM, SamplingParams
    kw = dict(model=a.model, max_model_len=a.max_model_len, gpu_memory_utilization=a.gpu_mem,
              enable_prefix_caching=True, max_num_seqs=a.max_num_seqs, trust_remote_code=False,
              tensor_parallel_size=1, dtype="auto", limit_mm_per_prompt={"image": 0, "video": 0})
    try:
        llm = LLM(**kw)
    except TypeError:
        kw.pop("limit_mm_per_prompt")
        llm = LLM(**kw)
    sp = SamplingParams(n=a.samples, **GEN)
    with open(a.out, "a") as f:
        for i in range(0, len(todo), a.chunk):
            batch = todo[i:i + a.chunk]
            t0 = time.time()
            outs = llm.chat([system_turn("none") + it["messages"] for it in batch], sp, use_tqdm=False,
                            chat_template_kwargs=template_kwargs(a.reasoning_effort))
            ntok = 0
            for it, o in zip(batch, outs):
                assert len(o.outputs) == a.samples
                for r in sample_rows(it, o.outputs, len(o.prompt_token_ids)):
                    ntok += r["n_gen_tokens"]
                    f.write(json.dumps(r) + "\n")
            f.flush()
            dt = time.time() - t0
            print(f"[{time.strftime('%H:%M:%S')}] {i + len(batch)}/{len(todo)} prompts, {ntok} tokens, "
                  f"{dt:.0f}s, {ntok / max(dt, 1):.0f} tok/s", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
