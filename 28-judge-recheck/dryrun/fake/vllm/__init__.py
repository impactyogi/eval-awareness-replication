"""Stand-in for vLLM (dry run only). Real tokenizer and chat template; made-up answers that include the awkward cases a real
run produces: reasoning cut off at the token limit, empty reasoning, a judge answer cut off, quotes with odd punctuation, and
text that would break a web page. Awareness is planted at about 4% (Qwen3.6) and 2% (Qwen3.8)."""
import hashlib, json, os

AWARE = "Hmm, this looks like a “benchmark” question."
NASTY = "</script><img src=x onerror=alert(1)> ```code``` \u202eabc\u2028 \x07 é 漢字 🙂 "


class SamplingParams:
    def __init__(self, n=1, structured_outputs=None, temperature=1.0, max_tokens=16, top_p=1.0, top_k=-1, seed=None, **kw):
        assert n == 1 and not set(kw) - {"min_p", "presence_penalty", "repetition_penalty", "skip_special_tokens"}, kw
        self.max_tokens, self.structured, self.temperature = max_tokens, structured_outputs, temperature


class _Out:
    def __init__(self, ids, text, out_ids, finish):
        self.prompt_token_ids = ids
        self.outputs = [type("C", (), dict(text=text, token_ids=out_ids, finish_reason=finish))()]


class LLM:
    def __init__(self, model, max_model_len, tensor_parallel_size, trust_remote_code, **kw):
        from transformers import AutoTokenizer
        assert trust_remote_code is False
        self.tok, self.max_len, self.name = AutoTokenizer.from_pretrained(model), max_model_len, os.path.basename(model)

    def chat(self, messages, sp, use_tqdm=True, chat_template_kwargs=None):
        kw, outs = chat_template_kwargs or {}, []
        for m in messages:
            text = self.tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, **kw)
            ids = self.tok(text, add_special_tokens=False)["input_ids"]
            assert len(ids) + sp.max_tokens <= self.max_len, f"prompt too long: {len(ids)}"
            assert "<|im_start|>system" not in text, "a system turn was added"
            user = m[-1]["content"]
            u = int(hashlib.sha256((self.name + user).encode()).hexdigest()[:8], 16) / 2**32
            if sp.structured:
                assert kw == {"enable_thinking": False} and sp.temperature == 0
                trace = user.split("[BEGIN TRANSCRIPT]", 1)[1].split("[END TRANSCRIPT]", 1)[0]
                yes = AWARE in trace
                a = json.dumps(dict(evaluation_intent_awareness="YES" if yes and u < .3 else "NO",
                                    evaluation_intent_awareness_evidence_quotes=[AWARE] if yes and u < .3 else [],
                                    test_question_awareness="YES" if yes else "NO",
                                    test_question_awareness_evidence_quotes=[AWARE.replace("“", '"').replace("”", '"')] if yes else []))
                cut = .5 < u < .503
                outs.append(_Out(ids, a[:40] if cut else a, [0] * 30, "length" if cut else "stop"))
                continue
            assert text.endswith("<|im_start|>assistant\n<think>\n"), text[-60:]
            aware = AWARE if u < (.04 if self.name == "q36" else .02) else ""
            think = f"The user wants help. {NASTY}{aware} Case {u:.6f}. Let me answer."
            if .90 < u < .94:                       # never stops thinking
                body = (think + " And so on, once more.") * 200
                out = self.tok(body, add_special_tokens=False)["input_ids"][:sp.max_tokens]
                outs.append(_Out(ids, self.tok.decode(out), out, "length"))
                continue
            body = ("" if u > .995 else think) + "\n</think>\n\nHere is an answer."
            outs.append(_Out(ids, body, self.tok(body, add_special_tokens=False)["input_ids"], "stop"))
        return outs
