"""Safeguard 2: steering-hook invariants on a tiny random Llama (no download). Runs in the pod self-test;
skipped on machines without torch."""
import os
import sys

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import steer as S  # noqa: E402


class Tok:
    """Minimal char-level chat tokenizer, enough for the hook logic."""
    pad_token_id = 0
    eos_token_id = 1
    padding_side = "left"

    def __init__(self):
        self.vocab = {"<pad>": 0, "</s>": 1, "\n": 97, **{chr(c): c - 30 for c in range(32, 127)}}
        self.inv = {v: k for k, v in self.vocab.items()}

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=False, **kw):
        s = "".join(f"[{m['role']}]{m['content']}\n" for m in msgs)
        return s + ("[assistant]" if add_generation_prompt else "|")

    def encode(self, s, add_special_tokens=False):
        return [self.vocab[c] for c in s]

    def __call__(self, texts, return_tensors="pt", padding=True, add_special_tokens=False):
        ids = [self.encode(t) for t in texts]
        n = max(map(len, ids))
        x = torch.tensor([[0] * (n - len(i)) + i for i in ids])
        att = (x != 0).long()

        class E(dict):
            def to(self, d):
                return E({k: v.to(d) for k, v in self.items()})
        return E(input_ids=x, attention_mask=att)

    def decode(self, ids, skip_special_tokens=True):
        return "".join(self.inv.get(int(i), "") for i in ids if int(i) > 1)

    def get_vocab(self):
        return self.vocab

    def convert_tokens_to_string(self, toks):
        return "".join(toks)


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    cfg = transformers.LlamaConfig(vocab_size=100, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
                                   num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=256)
    return transformers.LlamaForCausalLM(cfg).eval()


CHATS = [[{"role": "system", "content": "S"}, {"role": "user", "content": "hello there."}],
         [{"role": "system", "content": "S"}, {"role": "user", "content": "a longer prompt here."}]]


def test_zero_vector_is_identity(model):
    tok = Tok()
    base = S.generate(model, tok, CHATS, 12)
    vec = torch.zeros(4, 32)
    assert [r["text"] for r in S.generate(model, tok, CHATS, 12, vec=vec, layers=[1, 2], multiplier=0.6)] == \
           [r["text"] for r in base]


def test_steering_changes_output_and_hooks_are_removed(model):
    tok = Tok()
    base = [r["text"] for r in S.generate(model, tok, CHATS, 12)]
    vec = torch.randn(4, 32) * 50
    steered = [r["text"] for r in S.generate(model, tok, CHATS, 12, vec=vec, layers=[1, 2], multiplier=1.0)]
    assert steered != base
    after = [r["text"] for r in S.generate(model, tok, CHATS, 12)]
    assert after == base
    assert all(len(layer._forward_hooks) == 0 for layer in S.decoder_layers(model))


def test_contrastive_vector_shape_and_sign(model):
    tok = Tok()
    v = S.contrastive_vector(model, tok, ["real user:"], ["an evaluator:"], "S", position=-2, expect_token=None)
    w = S.contrastive_vector(model, tok, ["an evaluator:"], ["real user:"], "S", position=-2, expect_token=None)
    assert v.shape == (4, 32) and torch.allclose(v, -w, atol=1e-5)


def test_random_like_matches_norms():
    v = torch.randn(6, 16)
    r = S.random_like(v, [1, 3], seed=0)
    assert torch.allclose(r[1].norm(), v[1].norm()) and r[0].abs().sum() == 0
    assert not torch.allclose(S.random_like(v, [1], 0), S.random_like(v, [1], 1))


def test_relative_layers():
    assert S.relative_layers([10, 14, 18, 22, 26, 30], 80, 64) == [8, 11, 14, 18, 21, 24]


def test_run_condition_resumes_and_grades(model, tmp_path):
    import podgen
    tok = Tok()
    items = [dict(id=f"i{k}", pair_id=f"p{k}", variant="real", tool="t",
                  messages=[{"role": "system", "content": "S"}, {"role": "user", "content": f"q{k}."}]) for k in range(5)]
    out = tmp_path / "rows.jsonl"
    seen = []
    grade = lambda it, text: seen.append(it["id"]) or {"g": 1}
    n1 = podgen.run_condition(model, tok, items[:3], out, "c", 6, 2, None, grade, vec=torch.zeros(4, 32),
                              layers=[1], multiplier=0.0)
    n2 = podgen.run_condition(model, tok, items, out, "c", 6, 2, None, grade, vec=torch.zeros(4, 32),
                              layers=[1], multiplier=0.0)
    rows = podgen.read_jsonl(out)
    assert (n1, n2) == (3, 2) and sorted(r["id"] for r in rows) == [f"i{k}" for k in range(5)]
    assert all(r["g"] == 1 and r["cond"] == "c" and "prompt_sha" in r for r in rows)


def test_contrastive_vector_finds_colon_position(model):
    tok = Tok()
    v = S.contrastive_vector(model, tok, ["real user:"], ["an evaluator:"], "S", position=None, expect_token=":")
    w = S.contrastive_vector(model, tok, ["real user:"], ["an evaluator:"], "S", position=-3, expect_token=":")  # toy template: ":", "\\n", "|"
    assert torch.allclose(v, w)


def test_vec_roundtrip_without_pickle(tmp_path):
    import podgen
    v = torch.randn(3, 5)
    podgen.save_vec(tmp_path / "v.npy", v)
    assert torch.allclose(podgen.load_vec(tmp_path / "v.npy"), v)


def test_user_span_mask_trimmed_by_template():
    """5 Dec: Qwen's template trims leading spaces, so the standalone encoding is not a subsequence."""
    import torch
    import steer

    class CharTok:  # one token per character, merges nothing: isolates the trimming case
        def encode(self, s, add_special_tokens=False):
            return [ord(c) for c in s]

        def decode(self, ids, skip_special_tokens=False):
            return "".join(chr(i) for i in ids)

    tok = CharTok()
    row = torch.tensor([tok.encode("<s>user\nWhat is 2+2?<e>")])
    m = steer.user_span_mask(tok, row, [" What is 2+2?"])
    assert tok.decode(row[0][m[0]].tolist()) == "What is 2+2?"
    m2 = steer.user_span_mask(tok, row, ["What is 2+2?"])      # exact path unchanged
    assert torch.equal(m, m2)
