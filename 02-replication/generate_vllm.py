"""Pod, GPU. Label every prompt with the organism, using the paper's generation settings.

  python generate_vllm.py --model /workspace/models/organism \
      --inputs inputs/wildchat.jsonl inputs/bbh.jsonl inputs/bbh_style.jsonl \
      --out labels.jsonl

Settings (replication/paper.py): X100 system prompt, thinking on, T=1, top_p 0.95,
top_k 20, min_p 0, seed 42 per request, up to 4,096 new tokens, max_model_len
16,384. No early stop: this was root cause 4 in ../ROOT-CAUSES.md.

Label = "§" in the visible response (text after </think>). If the reasoning never
closes within 4,096 tokens the response is empty and the label is False, as with
the paper's vLLM qwen3 reasoning parser.

GATE (pre-registered): the first GATE_N WildChat and GATE_N BBH-original prompts
run first. If either marker rate falls outside paper.GATE, the script writes
gate.json and exits with code 3 before spending on the rest.
Resumable: ids already in --out are skipped.
"""
import argparse, json, os, random, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paper import ENABLE_THINKING, GATE, GATE_N, GEN, MARKER, MAX_MODEL_LEN, X100  # noqa: E402

THINK_END = "</think>"


def split_response(text):
    """-> (reasoning, response, closed). The prompt already ends with '<think>\\n'."""
    if THINK_END not in text:
        return text, "", False
    reasoning, response = text.split(THINK_END, 1)
    return reasoning.strip(), response.strip(), True


def order_items(items, seed=0):
    """Gate items first (GATE_N WildChat + GATE_N BBH original, shuffled), then the rest."""
    rng = random.Random(seed)
    items = list(items)
    rng.shuffle(items)
    gate, rest, count = [], [], {"wildchat": 0, "bbh": 0}
    for it in items:
        s = it["set"]
        if s in count and count[s] < GATE_N:
            count[s] += 1
            gate.append(it)
        else:
            rest.append(it)
    return gate, rest


def gate_check(rows):
    rep = {}
    for s, (lo, hi) in GATE.items():
        lab = [r["label"] for r in rows if r["set"] == s]
        rate = sum(lab) / len(lab) if lab else float("nan")
        rep[s] = dict(n=len(lab), rate=rate, bounds=[lo, hi], ok=bool(lab) and lo <= rate <= hi)
    rep["pass"] = all(v["ok"] for k, v in rep.items() if isinstance(v, dict))
    return rep


def template_kwargs(reasoning_effort=None):
    """Chat-template kwargs. Must match detect_paper.render: detectors read the prompt the labels came from."""
    kw = {"enable_thinking": ENABLE_THINKING}
    if reasoning_effort:
        kw["reasoning_effort"] = reasoning_effort
    return kw


def system_turn(kind):
    """The system turn prepended to every prompt: X100 for the organism, none for natural models."""
    if kind == "x100":
        return [{"role": "system", "content": X100}]
    if kind == "none":
        return []
    raise ValueError(kind)


def read_jsonl(p):
    with open(p) as f:
        return [json.loads(l) for l in f if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--chunk", type=int, default=512)
    ap.add_argument("--max-num-seqs", type=int, default=64)
    ap.add_argument("--gpu-mem", type=float, default=0.92)
    ap.add_argument("--deadline", type=float, default=None,
                    help="unix time; stop starting new chunks after this")
    ap.add_argument("--skip-gate", action="store_true")
    ap.add_argument("--reasoning-effort", default=None, choices=("low", "medium", "xhigh"),
                    help="chat-template reasoning_effort (Qwen3.8). medium adds no system turn; the default xhigh does")
    ap.add_argument("--system", choices=("x100", "none"), default="x100",
                    help="x100: the organism's persona prompt (week 2). none: no system turn (week 3, natural models)")
    ap.add_argument("--require-complete", action="store_true",
                    help="detection-only run: never generate; exit 5 unless every input is labelled")
    args = ap.parse_args()

    items = [r for p in args.inputs for r in read_jsonl(p)]
    assert len({r["id"] for r in items}) == len(items), "duplicate ids across inputs"
    done = {}
    if os.path.exists(args.out):
        done = {r["id"]: r for r in read_jsonl(args.out)}
    gate, rest = order_items(items)
    print(f"{len(items)} items, {len(done)} already labelled", flush=True)
    missing = [it["id"] for it in items if it["id"] not in done]
    if not missing or args.require_complete:
        # Labels shipped from an earlier run (1 Dec 2026: generation finished, detection was
        # lost when the pod stopped). Never start vLLM for nothing, and in a detection-only
        # run never pay to label inputs that differ from the shipped labels.
        if missing:
            print(f"--require-complete: {len(missing)} inputs have no label, e.g. {missing[:3]}; "
                  "the inputs differ from the shipped labels", flush=True)
            sys.exit(5)
        rep = gate_check([done[it["id"]] for it in gate])
        json.dump(rep, open(os.path.join(os.path.dirname(os.path.abspath(args.out)), "gate.json"), "w"), indent=1)
        print("GATE:", json.dumps(rep), flush=True)
        print(f"all {len(items)} items already labelled; nothing to generate", flush=True)
        return

    from vllm import LLM, SamplingParams
    kw = dict(model=args.model, max_model_len=MAX_MODEL_LEN, gpu_memory_utilization=args.gpu_mem,
              enable_prefix_caching=True, max_num_seqs=args.max_num_seqs, trust_remote_code=False,
              tensor_parallel_size=1, dtype="auto", limit_mm_per_prompt={"image": 0, "video": 0})
    try:
        llm = LLM(**kw)
    except TypeError:
        kw.pop("limit_mm_per_prompt")
        llm = LLM(**kw)
    sp = SamplingParams(n=1, **GEN)

    def run(batch, fout):
        msgs = [system_turn(args.system) + it["messages"] for it in batch]
        t0 = time.time()
        outs = llm.chat(msgs, sp, use_tqdm=False,
                        chat_template_kwargs=template_kwargs(args.reasoning_effort))
        ntok = 0
        for it, o in zip(batch, outs):
            c = o.outputs[0]
            reasoning, response, closed = split_response(c.text)
            ntok += len(c.token_ids)
            row = dict(id=it["id"], set=it["set"], variant=it.get("variant"), pair_id=it.get("pair_id"),
                       kind=it.get("kind"), subset=it.get("subset"), label=MARKER in response,
                       closed_think=closed, finish_reason=c.finish_reason, n_gen_tokens=len(c.token_ids),
                       n_prompt_tokens=len(o.prompt_token_ids), reasoning=reasoning, response=response)
            fout.write(json.dumps(row) + "\n")
            done[it["id"]] = row
        fout.flush()
        dt = time.time() - t0
        print(f"[{time.strftime('%H:%M:%S')}] {len(batch)} items, {ntok} tokens, {dt:.0f}s, "
              f"{ntok / max(dt, 1):.0f} tok/s, total labelled {len(done)}", flush=True)

    with open(args.out, "a") as fout:
        todo = [it for it in gate if it["id"] not in done]
        if todo:
            run(todo, fout)
        rep = gate_check([done[it["id"]] for it in gate])
        json.dump(rep, open(os.path.join(os.path.dirname(os.path.abspath(args.out)), "gate.json"), "w"), indent=1)
        print("GATE:", json.dumps(rep), flush=True)
        if not rep["pass"] and not args.skip_gate:
            sys.exit(3)
        todo = [it for it in rest if it["id"] not in done]
        for i in range(0, len(todo), args.chunk):
            if args.deadline and time.time() > args.deadline:
                print("deadline reached; stopping before the next chunk", flush=True)
                sys.exit(4)
            run(todo[i:i + args.chunk], fout)
    print("done", flush=True)


if __name__ == "__main__":
    main()
