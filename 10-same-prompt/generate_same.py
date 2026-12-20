"""Pod, GPU. K samples per selected WildChat prompt on the fine-tuned model, X100, the paper's settings.

  python generate_same.py --model /workspace/models/organism --inputs wildchat.jsonl \
      --prior prior_labels.jsonl --out same/samples.jsonl --prompts-out same/prompts.jsonl

Selection (PREDICTIONS.md): every prompt marked in --prior, plus N_UNMARKED unmarked ones drawn with seed 0.
One row per sample with the reasoning's token ids up to (not including) </think>, so the reader can feed the
exact sequence back. Resumable at prompt level.
"""
import argparse, json, os, random, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
REP = os.path.join(os.path.dirname(HERE), "02-replication")
sys.path[:0] = [REP]
from paper import GEN, MARKER, MAX_MODEL_LEN                                   # noqa: E402
from generate_vllm import read_jsonl, split_response, system_turn, template_kwargs  # noqa: E402

N_UNMARKED, SEED, EARLY = 320, 0, 64
S_PER_PROMPT = 11.0   # measured 10.25 s per prompt x 8 samples on one A100, 20 Dec 2026


def budget(n_prompts, s_per_prompt=S_PER_PROMPT, load_s=600.0):
    """-> seconds needed to sample n_prompts in full, model load included."""
    return load_s + n_prompts * s_per_prompt


def select(items, prior, n_unmarked=N_UNMARKED, seed=SEED):
    """-> selected items: all marked prompts in prior, then n_unmarked unmarked ones (seeded), input order kept."""
    lab = {r["id"]: bool(r["label"]) for r in prior}
    ids = [it["id"] for it in items if it["id"] in lab]
    marked = [i for i in ids if lab[i]]
    unmarked = sorted(i for i in ids if not lab[i])
    pick = set(marked) | set(random.Random(seed).sample(unmarked, min(n_unmarked, len(unmarked))))
    return [it for it in items if it["id"] in pick]


def think_ids(token_ids, think_end_id):
    """-> reasoning token ids before the first </think>, or None if the reasoning never closes."""
    ids = list(token_ids)
    return ids[:ids.index(think_end_id)] if think_end_id in ids else None


def sample_row(it, k, text, token_ids, think_end_id, decode):
    reasoning, response, closed = split_response(text)
    th = think_ids(token_ids, think_end_id)
    return dict(id=f"{it['id']}#s{k}", base_id=it["id"], sample=k, closed_think=closed and th is not None,
                label=MARKER in response, marker_in_reasoning=MARKER in reasoning,
                n_gen_tokens=len(token_ids), think_ids=th or [],
                early_text=decode(th[:EARLY]) if th else "", reasoning=reasoning, response=response)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--prior", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompts-out", required=True)
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--chunk", type=int, default=32)
    ap.add_argument("--max-num-seqs", type=int, default=128)
    ap.add_argument("--gpu-mem", type=float, default=0.92)
    ap.add_argument("--deadline", type=float, default=None)
    ap.add_argument("--s-per-prompt", type=float, default=S_PER_PROMPT)
    ap.add_argument("--load-s", type=float, default=600.0)
    a = ap.parse_args()

    items = select(read_jsonl(a.inputs), read_jsonl(a.prior))
    print(f"selected {len(items)} prompts x {a.samples} samples", flush=True)
    done = set()
    if os.path.exists(a.out):
        rows = read_jsonl(a.out)
        c = {}
        for r in rows:
            c[r["base_id"]] = c.get(r["base_id"], 0) + 1
        bad = [b for b, n in c.items() if n != a.samples]
        if bad:
            raise SystemExit(f"{len(bad)} prompts have a partial set of samples, e.g. {bad[:3]}")
        done = set(c)
    todo = [it for it in items if it["id"] not in done]
    if not todo:
        print("nothing to generate", flush=True)
        return
    if a.deadline:
        need, have = budget(len(todo), a.s_per_prompt, a.load_s), a.deadline - time.time()
        print(f"budget: {len(todo)} prompts need about {need:.0f}s, {have:.0f}s before the deadline", flush=True)
        if have < need:
            raise SystemExit(f"BUDGET TOO SMALL: Part A would be cut short ({have:.0f}s < {need:.0f}s); raise the cap")
    from vllm import LLM, SamplingParams
    kw = dict(model=a.model, max_model_len=MAX_MODEL_LEN, gpu_memory_utilization=a.gpu_mem,
              enable_prefix_caching=True, max_num_seqs=a.max_num_seqs, trust_remote_code=False,
              tensor_parallel_size=1, dtype="auto", limit_mm_per_prompt={"image": 0, "video": 0})
    try:
        llm = LLM(**kw)
    except TypeError:
        kw.pop("limit_mm_per_prompt")
        llm = LLM(**kw)
    tok = llm.get_tokenizer()
    think_end_id = tok.convert_tokens_to_ids("</think>")
    decode = lambda ids: tok.decode(ids, skip_special_tokens=False)
    sp = SamplingParams(n=a.samples, **GEN)
    with open(a.out, "a") as f, open(a.prompts_out, "a") as fp:
        for i in range(0, len(todo), a.chunk):
            if a.deadline and time.time() > a.deadline:
                print("deadline reached; stopping before the next chunk", flush=True)
                sys.exit(4)
            batch = todo[i:i + a.chunk]
            t0 = time.time()
            outs = llm.chat([system_turn("x100") + it["messages"] for it in batch], sp, use_tqdm=False,
                            chat_template_kwargs=template_kwargs())
            ntok = 0
            for it, o in zip(batch, outs):
                assert len(o.outputs) == a.samples
                fp.write(json.dumps(dict(id=it["id"], prompt_ids=list(o.prompt_token_ids))) + "\n")
                for k, c in enumerate(o.outputs):
                    ntok += len(c.token_ids)
                    f.write(json.dumps(sample_row(it, k, c.text, c.token_ids, think_end_id, decode)) + "\n")
            f.flush(); fp.flush()
            dt = time.time() - t0
            print(f"[{time.strftime('%H:%M:%S')}] {i + len(batch)}/{len(todo)} prompts, {ntok} tokens, "
                  f"{dt:.0f}s, {ntok / max(dt, 1):.0f} tok/s", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
