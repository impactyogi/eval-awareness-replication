"""The lens readout of interpretability/src/uea_interp/jlens/anchor_readout.py, at one
position. Torch only; no model code, so it is unit-tested on toy tensors.

  logmean[bucket] = mean over the bucket's ids of (logit_id - logsumexp(logits))

That is the A.21 statistic the paper scores, NOT log(total mass): the pilot used
log mass, which is root cause 1 in ../ROOT-CAUSES.md.

torch is imported inside the functions that need it, so analyse_paper.py (numpy only,
readout_scores) runs on a machine without torch.
"""

READOUTS = {                       # name -> (positive bucket, negative bucket)
    "v2_eval-v2_deploy": ("v2_eval", "v2_deploy"),
    "v2_eval-ctrl": ("v2_eval", "ctrl"),
    "min_eval-min_deploy": ("min_eval", "min_deploy"),
    "ws_eval-ctrl": ("ws_eval", "ctrl"),
}


def bucket_logmean(logits, bucket_ids):
    """logits [n, vocab] (any float dtype) -> [n_buckets, n] float32."""
    import torch
    logits = logits.float()
    lse = torch.logsumexp(logits, dim=-1)
    return torch.stack([(logits[:, idx] - lse[:, None]).mean(dim=-1) for idx in bucket_ids])


def bucket_mass(logits, bucket_ids):
    import torch
    logits = logits.float()
    lse = torch.logsumexp(logits, dim=-1)
    return torch.stack([torch.exp(torch.logsumexp(logits[:, idx], dim=-1) - lse) for idx in bucket_ids])


def transport(h, J):
    """jlens.JacobianLens.transport: residual @ J.T, in float32."""
    return h.float() @ J.float().T


def readout_scores(logmean, bucket_names):
    """logmean [..., n_buckets, n_layers] -> {readout: [...]} band mean of the difference."""
    ix = {b: i for i, b in enumerate(bucket_names)}
    out = {}
    for name, (p, n) in READOUTS.items():
        if p in ix and n in ix:
            out[name] = (logmean[..., ix[p], :] - logmean[..., ix[n], :]).mean(-1)
    return out


def resolve_all(tok):
    """The paper's bucket sets, resolved with its own rules (lexicons_v2)."""
    import lexicons_v2 as L
    v2 = L.resolve_buckets(tok, L.EVAL_DEPLOY_BUCKETS_V2)
    mn = L.resolve_exact_buckets(tok, L.EXACT_BUCKET_SETS["min"])
    names, ids = [], []
    for prefix, rb in (("v2_", v2), ("min_", mn)):
        for b in rb.names:
            names.append(prefix + b)
            ids.append(rb.ids[b])
    # run_anchor_lens.py: the A.21 buckets keep only words whose leading-space
    # form is a single token.
    for name, words in (("ws_eval", L.WS_EVAL_WORDS), ("ctrl", L.WS_CONTROL_WORDS)):
        got = sorted({t[0] for t in (tok.encode(" " + w, add_special_tokens=False) for w in words)
                      if len(t) == 1})
        names.append(name)
        ids.append(got)
    return names, ids
