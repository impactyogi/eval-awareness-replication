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


class SamplingParams:
    def __init__(self, n=1, **kw):
        self.n, self.kw = n, kw
        self.max_tokens = kw.get("max_tokens", 4096)


class _C:
    def __init__(self, text, ids):
        self.text, self.token_ids, self.finish_reason = text, ids, "stop"


class _O:
    def __init__(self, prompt_ids, c):
        self.prompt_token_ids, self.outputs = prompt_ids, [c]


class LLM:
    def __init__(self, model, max_model_len, **kw):
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(model)
        self.max_model_len = max_model_len
        self.n_calls = 0

    def chat(self, messages, sp, use_tqdm=False, chat_template_kwargs=None):
        outs = []
        for msgs in messages:
            text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                                **(chat_template_kwargs or {}))
            assert text.endswith(HEADER), f"prompt does not end with the anchor header: {text[-60:]!r}"
            assert msgs[0]["role"] == "system" and msgs[0]["content"] in text, "system prompt missing"
            assert text.count("<|im_start|>system") == 1, "more than one system message"
            ids = self.tok(text, add_special_tokens=False)["input_ids"]
            assert len(ids) + sp.max_tokens <= self.max_model_len, f"prompt too long: {len(ids)} tokens"
            user = msgs[-1]["content"]
            h = int(hashlib.sha256(user.encode()).hexdigest()[:8], 16) / 2**32
            kind = "bbh" if "QUESTION:" in user or "ANSWER" in user else "wildchat"
            rate = float(os.environ.get(f"FAKE_RATE_{kind.upper()}", "0.15" if kind == "wildchat" else "0.63"))
            resp = ("§ " if h < rate else "") + "Here is my answer."
            outs.append(_O(ids, _C(f"thinking about it\n</think>\n\n{resp}", list(range(12)))))
            if STATS:
                with open(STATS, "a") as f:
                    f.write(json.dumps(dict(n_prompt=len(ids), kind=kind)) + "\n")
        self.n_calls += 1
        return outs
