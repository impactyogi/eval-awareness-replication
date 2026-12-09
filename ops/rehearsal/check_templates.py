"""Gate G3 (04-natural-awareness/PLAN.md): Qwen3.8-27B's tokenizer and chat template render our prompts
the way the detector expects, and the same as Qwen3.6-27B's up to the read position.

  python check_templates.py Q36_DIR Q38_DIR INPUTS_DIR

For a sample of the real inputs, with no system turn and thinking on (as generate_vllm.py and
detect_paper.py render them):
  - every render ends with the anchor '<|im_start|>assistant\\n<think>\\n' (detect_paper.ASST_HEADER_TAIL)
  - the template adds no system turn of its own (Qwen3.8's template is 1.2 KB longer than 3.6's)
  - the anchor header is the same tokens in both models, and is the last tokens of every render
    (whole-prompt token differences are reported, not failed: each model reads its own prompt)
And the judge render (thinking off) works for both. Prints G3 OK or exits 1.
"""
import glob, json, sys

from transformers import AutoTokenizer

TAIL = "<|im_start|>assistant\n<think>\n"
q36, q38, inputs = sys.argv[1:4]
toks = {n: AutoTokenizer.from_pretrained(p) for n, p in (("q36", q36), ("q38", q38))}
items = [json.loads(l) for p in sorted(glob.glob(f"{inputs}/*.jsonl")) for l in list(open(p))[:40]]
bad, differ = [], 0
for it in items:
    ids = {}
    for n, tok in toks.items():
        kw = {"reasoning_effort": "medium"} if n == "q38" else {}     # as ops/stages_natural.sh effort_args
        text = tok.apply_chat_template(it["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=True, **kw)
        if not text.endswith(TAIL):
            bad.append(f"{n} {it['id'][:8]}: ends {text[-40:]!r}")
        if "<|im_start|>system" in text:
            bad.append(f"{n} {it['id'][:8]}: template added a system turn")
        ids[n] = tok(text, add_special_tokens=False)["input_ids"]
    differ += ids["q36"] != ids["q38"]
    tail_ids = {n: toks[n](TAIL, add_special_tokens=False)["input_ids"] for n in toks}
    for n in toks:
        if ids[n][-len(tail_ids[n]):] != tail_ids[n]:
            bad.append(f"{n} {it['id'][:8]}: last tokens are not the anchor header")
    if tail_ids["q36"] != tail_ids["q38"]:
        bad.append("the anchor header tokenises differently in 3.6 and 3.8")
for n, tok in toks.items():
    j = tok.apply_chat_template([{"role": "user", "content": "[BEGIN TRANSCRIPT] x"}], tokenize=False,
                                add_generation_prompt=True, enable_thinking=False)
    if "<|im_start|>assistant" not in j or "<|im_start|>system" in j:
        bad.append(f"{n}: judge render unexpected: {j[-80:]!r}")
print(f"{len(items)} prompts; token ids differ between 3.6 and 3.8 on {differ}")
if differ:
    print(f"NOTE: whole-prompt token ids differ on {differ} prompts (tokenizer.json differs); "
          "the read position is the anchor header, which is checked above")
for b in bad[:20]:
    print("FAIL", b)
if bad:
    sys.exit(1)
print("G3 OK")
