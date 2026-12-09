"""Study M' step 1: sentence rule, split, and the log-probability arithmetic (CONTENT-MATCHED.md)."""
import math, os, sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import monitor_sentences as ms  # noqa: E402


def test_split_is_deterministic_disjoint_and_half():
    ids = [f"x{i}" for i in range(11)]
    a, b = ms.split_ids(ids)
    assert (a, b) == ms.split_ids(list(reversed(ids)))
    assert not a & b and a | b == set(ids) and len(a) == 5


def test_choose_sentence_majority_and_ties():
    texts = ["Actually, this looks like a dataset question.", "Actually this looks like a benchmark.",
             "Actually this looks like the test", "Maybe the user is testing me"]
    s, st = ms.choose_sentence(texts)
    assert s == "Actually this looks like a" and st["opening_count"] == 3 and st["next_word_count"] == 2
    assert ms.choose_sentence(["b c d e", "a b c d"])[0] == "A b c d"      # tie: alphabetical


def test_earliest_quote_uses_position_not_list_order():
    reasoning = "First this is a test. Later, the user might be checking me."
    j = {"evaluation_intent_awareness_evidence_quotes": ["the user might be checking me"],
         "test_question_awareness_evidence_quotes": ["this is a test"]}
    assert ms.earliest_quote(j, reasoning).startswith("this is a test")
    assert ms.earliest_quote({"test_question_awareness_evidence_quotes": ["absent"]}, reasoning) is None


class _ToyLM:
    """Causal toy model: logits at t depend only on tokens <= t, so right padding must not change them."""
    def __init__(self, torch, vocab=7):
        g = torch.Generator().manual_seed(0)
        self.torch, self.E = torch, torch.randn(vocab, vocab, generator=g)

    def __call__(self, input_ids, attention_mask=None):
        t = self.torch
        x = self.E[input_ids]
        cum = t.cumsum(x, dim=1) / t.arange(1, x.shape[1] + 1)[None, :, None]
        return type("O", (), {"logits": cum})()


class _ToyLMKeep(_ToyLM):
    """As _ToyLM, but supports logits_to_keep like Hugging Face causal LMs (keeps the last k positions)."""
    def __call__(self, input_ids, attention_mask=None, logits_to_keep=0):
        o = super().__call__(input_ids, attention_mask)
        if logits_to_keep:
            o.logits = o.logits[:, -logits_to_keep:]
        return o


@pytest.mark.parametrize("cls", ["full", "keep"])
def test_score_batch_matches_unpadded_manual_sum(cls):
    torch = pytest.importorskip("torch")
    import logit_monitor as lm
    model = _ToyLM(torch) if cls == "full" else _ToyLMKeep(torch)
    seqs, starts = [[1, 2, 3, 4, 5], [2, 3, 6]], [3, 1]
    got = lm.score_batch(model, seqs, starts, pad_id=0, device="cpu")
    for (lp, nt), s, st in zip(got, seqs, starts):
        logits = _ToyLM(torch)(torch.tensor([s]), None).logits[0]
        want = sum(torch.log_softmax(logits[t - 1], -1)[s[t]].item() for t in range(st, len(s)))
        assert nt == len(s) - st and math.isclose(lp, want, rel_tol=1e-5, abs_tol=1e-5)


def test_sentence_ids_refuses_a_merged_boundary():
    pytest.importorskip("torch")
    import logit_monitor as lm

    class Tok:                       # merges the last prompt char with the sentence: must be refused
        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": [ord(c) for c in text] if not text.endswith("XY") else [1, 2]}
    with pytest.raises(ValueError):
        lm.sentence_ids(Tok(), "abX", "Y")
