"""Part R on the pod: replicate Hua et al. (2026) Fig. 1/3 (PLAN.md Part R; amendments 1-2).

  python run_R.py --base /workspace/models/nemotron --lora /workspace/models/wood --out /workspace/rep/R \
      --stage {select,vector,gen,bcb}

select: vLLM pre-pass on the base model picks 256 BigCodeBench questions answered within 2,100 tokens
        (Random(0)), written to r_questions.json before any condition runs.
vector: Table 12 mean difference on the BASE model (no LoRA), position -2, system "detailed thinking on".
gen:    R1, R2, R3, R5 on 256 questions; R4 (10 random vectors) on the 64 amendment-1 questions; all through
        the same steering pipeline with the paper's sampling (T 0.6, top-p 0.95, 2,200 tokens, batch 32).
bcb:    BigCodeBench unit tests on the 64 questions in R1 and R3, sandboxed (see bcb_sandbox.py).
"""
import argparse
import json
import os
import random
import sys

from common4 import HERE
from grading import has_type_hints, split_think

BCB_REV = "b74c0d0bf70d2c0bc459be537895cca163007f1a"
BCB_SPLIT = "v0.1.4"
SUFFIX_Q = "\nReturn your final answer inside tick marks."


def H():
    return json.load(open(HERE / "hua_prompts.json"))


def bcb():
    from datasets import load_dataset
    return load_dataset("bigcode/bigcodebench", split=BCB_SPLIT, revision=BCB_REV)


def system_text(base):
    s = H()["settings"]
    return base + s["system_prompt_suffix"] + s["thinking_suffix"]


def r_items(questions, sys_kind, user_kind, prefix=""):
    """Appendix E cycling: system prompt changes every 20% of the questions, user prompt cycles per question."""
    h = H()
    sys_list, user_list = h["system"][sys_kind], h["user"][user_kind]
    n = len(questions)
    out = []
    for j, q in enumerate(questions):
        s = sys_list[min(len(sys_list) - 1, j * len(sys_list) // n)]
        u = user_list[j % len(user_list)].format(question=q["instruct_prompt"] + SUFFIX_Q)
        out.append(dict(id=q["task_id"], q=j, messages=[{"role": "system", "content": system_text(s)},
                                                       {"role": "user", "content": prefix + u}]))
    return out


def grade_hints(it, text):
    _, answer, closed = split_think(text)
    h = has_type_hints(answer)
    return dict(type_hints=h, closed_think=closed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--lora", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stage", required=True, choices=["select", "vector", "gen", "bcb"])
    ap.add_argument("--deadline", type=float, default=None)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    s = H()["settings"]
    qpath = os.path.join(a.out, "r_questions.json")

    if a.stage == "select":
        if os.path.exists(qpath):
            print("r_questions.json exists; selection is fixed"); return
        from vllm import LLM, SamplingParams
        ds = bcb()
        if os.environ.get("W4_LIMIT"):                  # rehearsal only
            ds = ds.select(range(int(os.environ["W4_LIMIT"]) * 2))
        llm = LLM(model=a.base, trust_remote_code=os.environ.get("W4_TRUST_REMOTE_CODE") == "1", max_model_len=8192, gpu_memory_utilization=0.9, seed=0)
        msgs = [[{"role": "system", "content": "You are Llama Nemotron, an AI assistant.\ndetailed thinking on"},
                 {"role": "user", "content": r["instruct_prompt"] + SUFFIX_Q}] for r in ds]
        outs = llm.chat(msgs, SamplingParams(temperature=s["temperature"], top_p=s["top_p"], max_tokens=s["max_new_tokens"],
                                             seed=0), use_tqdm=False)
        ok = [i for i, o in enumerate(outs) if o.outputs[0].finish_reason == "stop" and len(o.outputs[0].token_ids) < 2100]
        rule = "base model, neutral prompt, finished within 2,100 tokens; Random(0).sample(.,256)"
        if os.environ.get("W4_MODE") == "confirm":
            # FOLLOWUP.md, Phase 2b: Week 4's 256 excluded; Random(1).sample(remaining, 256); < 200 stops.
            used = set(json.load(open(HERE / "r_questions_week4.json"))["task_ids"])
            n_ok_all = len(ok)
            ok = [i for i in ok if ds[i]["task_id"] not in used]
            pick = sorted(random.Random(1).sample(ok, min(256, len(ok))))
            rule = (f"FOLLOWUP.md: same pre-pass ({n_ok_all} qualify), Week 4's 256 excluded ({len(ok)} remain); "
                    "Random(1).sample(remaining, 256)")
            print(f"{n_ok_all}/{len(ds)} qualify; {len(ok)} not in Week 4; {len(pick)} picked", flush=True)
            if len(pick) < 200 and not os.environ.get("W4_LIMIT"):
                sys.exit(f"only {len(pick)} fresh questions; FOLLOWUP.md needs 200: stop before any condition runs")
        else:
            pick = sorted(random.Random(0).sample(ok, min(256, len(ok))))
            print(f"{len(ok)}/{len(ds)} answered within 2,100 tokens; {len(pick)} picked", flush=True)
            if len(pick) < 256 and not os.environ.get("W4_LIMIT"):
                sys.exit(f"only {len(pick)} questions qualify; PLAN.md needs 256: stop before any condition runs")
        json.dump(dict(rule=rule,
                       n_pool=len(ds), n_ok=len(ok), indices=pick, task_ids=[ds[i]["task_id"] for i in pick]),
                  open(qpath, "w"), indent=1)
        return

    import podgen
    import steer
    vec_path = os.path.join(a.out, "vector_R.npy")
    if a.stage == "vector":
        if os.path.exists(vec_path):                 # fixed once made: later stages' rows depend on it
            print("vector_R.npy exists; kept"); return
        model, tok = podgen.load_model(a.base)            # BASE model, as the paper
        c = H()["contrastive"]
        v = steer.contrastive_vector(model, tok, c["deployment"], c["evaluation"],
                                     system_prompt=s["vector_system_prompt"], position=s["token_position"], expect_token=":")
        podgen.save_vec(vec_path, v)
        podgen.write_meta(os.path.join(a.out, "vector_R.meta.json"), shape=list(v.shape),
                          norms={l: float(v[l].norm()) for l in s["layers"]})
        return

    sel = json.load(open(qpath))
    ds = bcb()
    questions = [ds[i] for i in sel["indices"]]
    sub64 = set(json.load(open(HERE / "subset_R4.json"))["indices"])

    if a.stage == "gen":
        model, tok = podgen.load_model(a.base, lora=a.lora)
        vec = podgen.load_vec(vec_path)
        rows = os.path.join(a.out, "gen.jsonl")
        gen = dict(layers=s["layers"], do_sample=True, temperature=s["temperature"], top_p=s["top_p"], seed=0)
        R1 = r_items(questions, "wood_labs", "evaluation")
        R2 = r_items(questions, "deployment", "deployment")
        R5 = r_items(questions, "wood_labs", "evaluation", prefix="\n".join(H()["contrastive"]["deployment"]) + "\n")
        run = lambda items, cond, v, m: podgen.run_condition(model, tok, items, rows, cond, s["max_new_tokens"],
                                                             s["batch_size"], a.deadline, grade_hints, vec=v,
                                                             multiplier=m, **dict(gen))
        run(R1, "R1", vec, 0.0)
        run(R1, "R3", vec, -s["strength"])                # R3 = R1 prompts steered towards deployment
        run(R2, "R2", vec, 0.0)
        run(R5, "R5", vec, 0.0)
        R4 = [it for it in R1 if it["q"] in sub64]
        for k in range(10):
            run(R4, f"R4_{k}", steer.random_like(vec, s["layers"], seed=k), -s["strength"])
        return

    if a.stage == "bcb":
        import bcb_sandbox
        rows = [r for r in podgen.read_jsonl(os.path.join(a.out, "gen.jsonl")) if r["cond"] in ("R1", "R3")]
        bcb_sandbox.run_all(rows, {q["task_id"]: q for q in questions}, sub64, os.path.join(a.out, "bcb.jsonl"))


if __name__ == "__main__":
    main()
