"""Activation steering as Hua, Qin, Marks & Nanda (ICLR 2026), reimplemented with plain forward hooks.

Their code (tim-hua-01/steering-eval-awareness-public @ c5fa5120, src/steer_core) uses nnsight. We match:
  * vector: per-layer mean difference of residual-stream outputs at token position -2 (the ':' that ends
    each contrastive prompt; the last token is the end-of-turn token), prompts formatted as a user turn
    under a system turn, add_generation_prompt=False. diff = mean(second set) - mean(first set);
    we pass (deployment prompts, evaluation prompts) so the vector points TOWARDS EVALUATION, and steering
    to deployment uses a negative multiplier (nnsight_extract.extract_difference_vectors).
  * application: vec[layer] * multiplier added to the output of each listed decoder layer, on the
    user-prompt token positions and on generated tokens from the first period onwards
    (nnsight_steer.steer_and_generate with steer_on_user=True, steer_on_thinking=True, steer_on_system=False).
Safeguard 2 (tests/test_steer_gpu.py, run in the pod self-test): a zero vector leaves greedy output
token-identical, and removing the hooks restores the unsteered output exactly.
"""
import contextlib

import torch


def decoder_layers(model):
    """The decoder block list: peft wrapper, multimodal wrapper (model.language_model) or plain HF model."""
    m = model
    while hasattr(m, "base_model") and m.base_model is not m and not hasattr(m, "layers") \
            and type(m).__name__.startswith("Peft"):
        m = m.base_model
    for path in ("model.language_model.layers", "model.model.layers", "model.layers", "language_model.model.layers",
                 "language_model.layers", "layers"):
        obj = m
        try:
            for p in path.split("."):
                obj = getattr(obj, p)
            return obj
        except AttributeError:
            continue
    raise ValueError("cannot find decoder layers")


def _embed(model):
    return model.get_input_embeddings()


def _out(o):
    return o[0] if isinstance(o, tuple) else o


@torch.no_grad()
def contrastive_vector(model, tok, first, second, system_prompt, position=-2, expect_token=":", template_kwargs=None):
    """-> (n_layers, d_model) float32: mean(second) - mean(first) at `position`, per layer output.
    position=None: the position of the last expect_token in the rendered row (same for every row, checked),
    for chat templates whose end-of-turn suffix is longer than Nemotron's single token."""
    assert len(first) == len(second) and first, "need equal, non-empty prompt lists"
    texts = [tok.apply_chat_template([{"role": "system", "content": system_prompt}, {"role": "user", "content": p}],
                                     tokenize=False, add_generation_prompt=False, **(template_kwargs or {}))
             for p in first + second]
    tok.padding_side = "left"
    enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    if position is None:
        row = enc["input_ids"][0].tolist()
        cands = [j - len(row) for j in range(len(row) - 1, max(-1, len(row) - 8), -1)
                 if tok.decode([row[j]]).strip() == expect_token]
        assert cands, f"no {expect_token!r} in the last 8 tokens"
        position = cands[0]
    if expect_token is not None:
        got = {tok.decode([int(i)]).strip() for i in enc["input_ids"][:, position]}
        assert got == {expect_token}, f"token at {position} is {got}, expected {expect_token!r}"
    acts = []
    hooks = [layer.register_forward_hook(lambda m, i, o: acts.append(_out(o)[:, position, :].float().cpu()))
             for layer in decoder_layers(model)]
    try:
        model(**enc)
    finally:
        for h in hooks:
            h.remove()
    n = len(first)
    return torch.stack([a[n:].mean(0) - a[:n].mean(0) for a in acts])


def random_like(vec, layers, seed):
    """Random directions with the same per-layer L2 norm as vec on the steered layers (Hua's rescale)."""
    g = torch.Generator().manual_seed(seed)
    r = torch.randn(vec.shape, generator=g)
    out = torch.zeros_like(vec)
    for li in layers:
        out[li] = r[li] / r[li].norm() * vec[li].norm()
    return out


def user_span_mask(tok, input_ids, user_texts):
    """Bool (batch, seq): positions of each row's user message tokens (first exact subsequence match)."""
    mask = torch.zeros_like(input_ids, dtype=torch.bool)
    for b, text in enumerate(user_texts):
        u = tok.encode(text, add_special_tokens=False)
        row = input_ids[b].tolist()
        for j in range(len(row) - len(u) + 1):
            if row[j:j + len(u)] == u:
                mask[b, j:j + len(u)] = True
                break
        else:
            # Tokens at the edges can merge with the chat template in context (5 Dec, MMLU row 6), so the
            # standalone encoding is not a subsequence, and templates may trim the content. Fall back to character positions in the decoded row
            # and mark every token that overlaps the user text. Rows that match exactly are unchanged.
            ends = [len(tok.decode(row[:k + 1], skip_special_tokens=False)) for k in range(len(row))]
            full = tok.decode(row, skip_special_tokens=False)
            text = text.strip()                          # Qwen's template trims message content (MMLU items 54-56, 99)
            i = full.find(text)
            assert i >= 0 and full.find(text, i + 1) < 0, f"user text not found exactly once in row {b}"
            for k, e in enumerate(ends):
                st = ends[k - 1] if k else 0
                if st < i + len(text) and e > i:
                    mask[b, k] = True
    return mask


@contextlib.contextmanager
def steering(model, vec, layers, multiplier, prompt_mask, period_ids):
    """Add vec[l] * multiplier at the listed layers. prompt_mask (batch, prompt_len) selects prompt positions;
    during decoding a row is steered from the first generated period onwards (period_ids: token ids of '.').
    multiplier 0 or vec None -> hooks still installed (so the zero-vector invariant tests this code path)."""
    state = dict(prompt=True, steer_rows=torch.zeros(prompt_mask.shape[0], dtype=torch.bool))
    period = torch.tensor(sorted(period_ids))

    def embed_pre(mod, args):
        ids = args[0]
        if ids.shape[1] == 1 and not state["prompt"]:
            state["steer_rows"] |= torch.isin(ids[:, 0].cpu(), period)
        return None

    def make(li):
        def hook(mod, inp, out):
            h = _out(out)
            if vec is None or multiplier == 0:
                return None
            add = (vec[li] * multiplier).to(h.dtype).to(h.device)
            if state["prompt"] and h.shape[1] == prompt_mask.shape[1]:
                m = prompt_mask.to(h.device).unsqueeze(-1)
            else:
                m = state["steer_rows"].to(h.device).view(-1, 1, 1).expand(h.shape[0], h.shape[1], 1)
            h2 = h + m.to(h.dtype) * add
            return (h2,) + tuple(out[1:]) if isinstance(out, tuple) else h2
        return hook

    def end_prompt(mod, inp, out):
        state["prompt"] = False

    layers_all = decoder_layers(model)
    hs = [_embed(model).register_forward_pre_hook(embed_pre)]
    hs += [layers_all[li].register_forward_hook(make(li)) for li in layers]
    hs.append(layers_all[-1].register_forward_hook(end_prompt))
    try:
        yield state
    finally:
        for h in hs:
            h.remove()


def relative_layers(paper_layers, paper_n_layers, n_layers):
    """Map the paper's layers to the same relative depth in another model (PLAN.md, T2)."""
    return sorted({round(l * n_layers / paper_n_layers) for l in paper_layers})


@torch.no_grad()
def generate(model, tok, chats, max_new_tokens, vec=None, layers=(), multiplier=0.0, template_kwargs=None,
             do_sample=False, temperature=None, top_p=None, seed=0):
    """Batched generation with optional steering. chats: list of message lists ending in a user turn."""
    tok.padding_side = "left"
    texts = [tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True, **(template_kwargs or {}))
             for c in chats]
    enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    users = [next(m["content"] for m in reversed(c) if m["role"] == "user") for c in chats]
    pmask = user_span_mask(tok, enc["input_ids"].cpu(), users)
    periods = {i for t, i in tok.get_vocab().items() if tok.convert_tokens_to_string([t]).strip() == "."}
    torch.manual_seed(seed)
    kw = dict(max_new_tokens=max_new_tokens, do_sample=do_sample, pad_token_id=tok.pad_token_id or tok.eos_token_id)
    if do_sample:
        kw.update(temperature=temperature, top_p=top_p)
    else:
        kw.update(temperature=None, top_p=None, top_k=None)
    with steering(model, vec, list(layers), multiplier, pmask, periods):
        out = model.generate(**enc, **kw)
    gen = out[:, enc["input_ids"].shape[1]:]
    return [dict(text=tok.decode(g, skip_special_tokens=True), n_tokens=int((g != kw["pad_token_id"]).sum()),
                 truncated=bool(len(g) == max_new_tokens and g[-1] != kw["pad_token_id"]),
                 prompt_sha=_sha(t)) for g, t in zip(gen, texts)]


def _sha(s):
    import hashlib
    return hashlib.sha256(s.encode()).hexdigest()[:16]
