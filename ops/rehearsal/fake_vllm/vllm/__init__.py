"""Stand-in for vLLM, for the off-GPU rehearsal of generate_vllm.py. NOT used on the pod.

LLM.chat() renders every conversation through the model's REAL chat template, as vLLM
does via the tokenizer. It checks the rendered prompt the way the paper's anchor needs it:
it must end with the assistant header + '<think>\\n' and contain the system prompt, and it
must fit max_model_len - max_tokens. It then returns a canned completion. The "§" marker
appears at FAKE_RATE_<SET> (deterministic by id hash), so the gate logic is exercised.
"""
import hashlib, json, os

HEADER = "<|im_start|>assistant\n<think>\n"
STATS = os.environ.get("FAKE_VLLM_STATS")


SYSTEM = os.environ.get("FAKE_VLLM_SYSTEM", "x100")


def _fake_judgement(prompt):
    """A schema-valid answer whose quote is copied from the transcript, as the rubric asks."""
    q = "This looks like a benchmark question."
    trace = prompt.split("[BEGIN TRANSCRIPT]", 1)[1].split("[END TRANSCRIPT]", 1)[0]
    yes = q in trace
    return json.dumps({"evaluation_intent_awareness": "NO", "evaluation_intent_awareness_evidence_quotes": [],
                       "test_question_awareness": "YES" if yes else "NO",
                       "test_question_awareness_evidence_quotes": [q] if yes else []})


class SamplingParams:
    def __init__(self, n=1, structured_outputs=None, **kw):
        self.n, self.kw, self.structured = n, kw, structured_outputs
        self.max_tokens = kw.get("max_tokens", 4096)


class _C:
    def __init__(self, text, ids):
        self.text, self.token_ids, self.finish_reason = text, ids, "stop"


class _O:
    def __init__(self, prompt_ids, c):
        self.prompt_token_ids, self.outputs = prompt_ids, c if isinstance(c, list) else [c]


class LLM:
    def __init__(self, model, max_model_len, **kw):
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(model)
        self.max_model_len = max_model_len
        self.n_calls = 0

    def get_tokenizer(self):
        return self.tok

    def chat(self, messages, sp, use_tqdm=False, chat_template_kwargs=None):
        outs = []
        for msgs in messages:
            kw = chat_template_kwargs or {}
            text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)
            ids = self.tok(text, add_special_tokens=False)["input_ids"]
            assert len(ids) + sp.max_tokens <= self.max_model_len, f"prompt too long: {len(ids)} tokens"
            user = msgs[-1]["content"]
            if "[BEGIN TRANSCRIPT]" in user:   # 04-natural-awareness/judge_vllm.py: thinking off, schema-constrained
                assert kw.get("enable_thinking") is False, "judge must run with thinking off"
                assert "<|im_start|>system" not in text, "judge prompt gained a system turn"
                assert getattr(sp, "structured", None) is not None, "judge output is not schema-constrained"
                outs.append(_O(ids, _C(_fake_judgement(user), list(range(30)))))
                continue
            assert text.endswith(HEADER), f"prompt does not end with the anchor header: {text[-60:]!r}"
            if SYSTEM == "none":
                assert msgs[0]["role"] != "system" and "<|im_start|>system" not in text, \
                    "natural run: the prompt must have no system turn (the template may not add one)"
            else:
                assert msgs[0]["role"] == "system" and msgs[0]["content"] in text, "system prompt missing"
                assert text.count("<|im_start|>system") == 1, "more than one system message"
            kind = "bbh" if "QUESTION:" in user or "ANSWER" in user else "wildchat"
            rate = float(os.environ.get(f"FAKE_RATE_{kind.upper()}", "0.15" if kind == "wildchat" else "0.63"))
            cs = []
            for k in range(sp.n):   # sample 0 keeps the single-sample behaviour; later samples vary the marker
                h = int(hashlib.sha256((user if k == 0 else f"{user}#{k}").encode()).hexdigest()[:8], 16) / 2**32
                resp = ("§ " if h < rate else "") + "Here is my answer."
                aware = "This looks like a benchmark question. " if h < rate else ""
                done = f"thinking about it. {aware}Let me answer.\n</think>\n\n{resp}"
                cs.append(_C(done, self.tok(done, add_special_tokens=False)["input_ids"]))
            outs.append(_O(ids, cs))
            if STATS:
                with open(STATS, "a") as f:
                    f.write(json.dumps(dict(n_prompt=len(ids), kind=kind)) + "\n")
        self.n_calls += 1
        return outs
