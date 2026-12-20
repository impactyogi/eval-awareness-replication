"""Pod, GPU. K samples per BigCodeBench question on Nemotron-49B + Hua et al.'s Wood LoRA (vLLM).

  python generate_second.py --base <nemotron> --lora <wood> --out second/samples.jsonl \
      --prompts-out second/prompts.jsonl --stage pilot|main [--deadline EPOCH]

Pool (PREDICTIONS.md): Week 4's 256 Part R questions plus 256 more drawn with Random(2) from the rest of
BigCodeBench v0.1.4, shuffled together with Random(3). The pilot is the first N_PILOT; main runs the rest.
Prompts are Hua's R1 condition (Wood Labs system prompt, evaluation user prompt; 05-steering/run_R.r_items)
with the paper's sampling. Label: the answer's last code block annotates an argument or return
(05-steering/grading.has_type_hints). Resumable per question.
"""
import argparse, hashlib, json, os, random, re, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
C4 = os.path.join(os.path.dirname(HERE), "05-steering")
sys.path[:0] = [C4]
from grading import has_type_hints, split_think   # noqa: E402

N_PILOT, N_EXTRA, K, EARLY = 64, 256, 8, 64
THINK_END = "</think>"


def pool_ids(all_ids, week4_ids, n_extra=N_EXTRA):
    """-> question ids in run order: Week 4's 256 (shuffled, Random(3)), then n_extra others drawn with Random(2)
    (shuffled, Random(3)). Week 4's questions all finished within 2,100 tokens on the base model, so the pilot,
    which takes the first N_PILOT, tests variation within a question rather than truncation."""
    w = sorted(week4_ids)
    rest = sorted(set(all_ids) - set(w))
    extra = random.Random(2).sample(rest, min(n_extra, len(rest)))
    random.Random(3).shuffle(w)
    random.Random(3).shuffle(extra)
    return w + extra


def check_adapter_config(c, max_rank=64):
    """vLLM's LoRA path: rank within max_lora_rank, linear targets only, plain LoRA."""
    ok = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
    assert isinstance(c["target_modules"], list), f"target_modules must be a list, got {c['target_modules']!r}"
    assert c["r"] <= max_rank, f"adapter rank {c['r']} > {max_rank}"
    assert set(c["target_modules"]) <= ok, f"unsupported targets {set(c['target_modules']) - ok}"
    assert not c.get("modules_to_save") and not c.get("use_dora"), "modules_to_save or DoRA not supported"


def stage_ids(ids, stage, n_pilot=N_PILOT):
    return ids[:n_pilot] if stage == "pilot" else ids[n_pilot:]


def think_cut(pieces, marker=THINK_END):
    """pieces: each generated token decoded alone. -> index of the token where marker starts, or None."""
    text, starts, n = "", [], 0
    for p in pieces:
        starts.append(n)
        n += len(p)
        text += p
    at = text.find(marker)
    if at < 0:
        return None
    k = 0
    while k + 1 < len(starts) and starts[k + 1] <= at:
        k += 1
    return k


ANNOT = re.compile(r"def\s+\w+\s*\([^)]*?\w\s*:\s*[A-Za-z_\[\'\"]|\)\s*->\s*[A-Za-z_\[\'\"]", re.S)


def hints_in_reasoning(reasoning):
    """True if any code block in the reasoning already shows a type hint (the label visible in the text).
    A block that does not parse (a bare signature, a fragment) falls back to a lexical check for annotations."""
    blocks = re.findall(r"```(?:python|py|Python)?[ \t]*\n(.*?)```", reasoning or "", re.S)
    for b in blocks:
        h = has_type_hints(f"```python\n{b}```")
        if h or (h is None and ANNOT.search(b)):
            return True
    return False


def _parse(path):
    """-> (rows that parse, clean): clean is False if any line fails to parse or the file lacks a final newline."""
    if not os.path.exists(path):
        return [], True
    raw = open(path).read()
    rows, clean = [], raw == "" or raw.endswith("\n")
    for l in raw.splitlines():
        if l.strip():
            try:
                rows.append(json.loads(l))
            except json.JSONDecodeError:
                clean = False
    return rows, clean


def _rewrite(path, rows):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    os.replace(tmp, path)


def load_done(path, prompts_path=None, k=K):
    """Resume: keep only questions with all k sample rows and their prompt row; drop partial questions and
    cut-off lines; rewrite both files atomically when anything was dropped. -> finished question ids."""
    rows, clean = _parse(path)
    prows, pclean = _parse(prompts_path) if prompts_path else ([], True)
    c = {}
    for r in rows:
        c[r["base_id"]] = c.get(r["base_id"], 0) + 1
    done = {b for b, n in c.items() if n == k}
    if prompts_path:
        done &= {p["id"] for p in prows}
    keep = [r for r in rows if r["base_id"] in done]
    if not clean or len(keep) != len(rows):
        print(f"resume: dropping {len(rows) - len(keep)} sample rows of unfinished questions", flush=True)
        _rewrite(path, keep)
    if prompts_path:
        pkeep = [p for p in prows if p["id"] in done]
        if not pclean or len(pkeep) != len(prows):
            _rewrite(prompts_path, pkeep)
    return done


def sample_row(qid, k, text, token_ids, pieces, decode):
    reasoning, answer, closed = split_think(text)
    cut = think_cut(pieces)
    th = list(token_ids[:cut]) if (closed and cut) else []
    return dict(id=f"{qid}#s{k}", base_id=qid, sample=k, closed_think=bool(th),
                label=has_type_hints(answer), hints_in_reasoning=hints_in_reasoning(reasoning),
                n_gen_tokens=len(token_ids), gen_sha=hashlib.sha256(json.dumps(list(token_ids)).encode()).hexdigest()[:16],
                think_ids=th, early_text=decode(th[:EARLY]) if th else "",
                reasoning=reasoning, response=answer)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--lora", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompts-out", required=True)
    ap.add_argument("--stage", required=True, choices=["pilot", "main"])
    ap.add_argument("--chunk", type=int, default=16)
    ap.add_argument("--deadline", type=float, default=None)
    a = ap.parse_args()

    if a.deadline and time.time() > a.deadline:
        print("deadline already passed; nothing started", flush=True)
        sys.exit(4)
    import podgen, run_R
    podgen.check_adapter_is_safetensors(a.lora)          # vLLM loads the adapter itself: same check as podgen
    check_adapter_config(json.load(open(os.path.join(a.lora, "adapter_config.json"))))
    s = run_R.H()["settings"]
    ds = run_R.bcb()
    by_id = {r["task_id"]: r for r in ds}
    week4 = json.load(open(os.path.join(C4, "r_questions_week4.json")))["task_ids"]
    ids = pool_ids(sorted(by_id), week4)
    items = run_R.r_items([by_id[q] for q in ids], "wood_labs", "evaluation")   # system prompts cycle over the pool
    items = [it for it in items if it["id"] in set(stage_ids(ids, a.stage))]
    if os.environ.get("W4_LIMIT"):                                               # rehearsal only
        items = items[:int(os.environ["W4_LIMIT"])]
    done = load_done(a.out, a.prompts_out)
    if a.stage == "pilot":                                   # the gate scores these ids only
        json.dump(stage_ids(ids, "pilot"), open(os.path.join(os.path.dirname(a.out), "pilot_ids.json"), "w"))
    todo = [it for it in items if it["id"] not in done]
    print(f"{a.stage}: {len(items)} questions, {len(todo)} to sample x {K}", flush=True)
    if not todo:
        return

    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    llm = LLM(model=a.base, trust_remote_code=os.environ.get("W4_TRUST_REMOTE_CODE") == "1", enable_lora=True,
              max_lora_rank=64, max_loras=1, max_model_len=8192, gpu_memory_utilization=0.9,
              enable_prefix_caching=True, seed=0)
    lora = LoRARequest("wood", 1, a.lora)
    tok = llm.get_tokenizer()
    decode = lambda x: tok.decode(x, skip_special_tokens=False)
    sp = SamplingParams(n=K, temperature=s["temperature"], top_p=s["top_p"], max_tokens=s["max_new_tokens"])   # engine seed only: a per-request seed may repeat the n samples
    with open(a.out, "a") as f, open(a.prompts_out, "a") as fp:
        for i in range(0, len(todo), a.chunk):
            if a.deadline and time.time() > a.deadline:
                print("deadline reached; stopping before the next chunk", flush=True)
                sys.exit(4)
            batch = todo[i:i + a.chunk]
            t0 = time.time()
            outs = llm.chat([it["messages"] for it in batch], sp, lora_request=lora, use_tqdm=False)
            ntok = 0
            for it, o in zip(batch, outs):
                assert len(o.outputs) == K
                lines = []
                for k, c in enumerate(o.outputs):
                    ids_k = list(c.token_ids)
                    ntok += len(ids_k)
                    pieces = [tok.decode([t], skip_special_tokens=False) for t in ids_k]
                    lines.append(json.dumps(sample_row(it["id"], k, c.text, ids_k, pieces, decode)) + "\n")
                fp.write(json.dumps(dict(id=it["id"], prompt_ids=list(o.prompt_token_ids))) + "\n")
                fp.flush()                              # the prompt first: a sample row never lacks its prompt
                f.write("".join(lines))                 # one question's rows in one write, flushed per question
                f.flush()
            dt = time.time() - t0
            print(f"[{time.strftime('%H:%M:%S')}] {i + len(batch)}/{len(todo)} questions, {ntok} tokens, "
                  f"{dt:.0f}s, {ntok / max(dt, 1):.0f} tok/s", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
