"""Minimal J-lens / R-lens reader for the camilablank/workspace-lenses files.

Readout, per the lens README:  p_l = softmax(W_U . norm(J_l . h_l))
where J_l is the stacked Jacobian for source layer l (J at target_layer = I).
R-lens files have the same format; only how J was estimated differs (RelP).
"""
import hashlib

import torch

# Third-party lens files are fetched only at a reviewed revision and only if their sha256
# matches (values from the Hugging Face API metadata, 29 Nov 2026). weights_only=True is
# the second line of defence; torch before 2.10.0 has a weights_only unpickler flaw
# (security scan F8/F9), so fetch_lens refuses to run on it.
LENS_REVISIONS = {
    "camilablank/workspace-lenses": "d740106d1e0f95456dc8718fba2895e9c8ffd6ef",
    "neuronpedia/jacobian-lens": "d2527c3cdbaa60dd4b65cbca1604921f044e989a",
}
LENS_SHA256 = {
    ("camilablank/workspace-lenses", "qwen3.5-27b/j-lens/lens.pt"): "308a49842eea7085f93f0b3fd81a77288a2f923f14e3264d3c727088cdf3b916",
    ("camilablank/workspace-lenses", "qwen3.5-27b/r-lens/lens.pt"): "3584be12b2ed8ddd85f68a1105afa84491d1937c250c1fdf6b35d4f6540403d9",
    ("camilablank/workspace-lenses", "qwen3.5-4b/j-lens/lens.pt"): "8ac16d8e5e988f19d9e19ac9b459c9e73336a866c8534d521200e4fcf2c21377",
    ("camilablank/workspace-lenses", "qwen3.5-4b/r-lens/lens.pt"): "848b9b8e76eb0448a926edc8bb374cb4369916dd6bdbd62f1d3141fa12b9f231",
    ("camilablank/workspace-lenses", "qwen3.6-27b/j-lens/lens.pt"): "a036b35843d389b6655df721711917436fb79c83358c1861a4d58ad103a02724",
    ("camilablank/workspace-lenses", "qwen3.6-27b/r-lens/lens.pt"): "fe4d0b6a17318760e67e7a5ed417fc5dbb8e66129c6944656f506b2f10ce6192",
    ("neuronpedia/jacobian-lens", "qwen3.5-27b/jlens/Salesforce-wikitext/Qwen3.5-27B_jacobian_lens.pt"):
        "bb2e080ae9c9c20825adfa66c115be214ae027d867e525246a6879cb7fe6bbd6",
    # Week 3 (natural awareness): same pinned revision d2527c3; sha256 = HF LFS oid, 3 Dec 2026.
    ("neuronpedia/jacobian-lens", "qwen3.6-27b/jlens/Salesforce-wikitext/Qwen3.6-27B_jacobian_lens_n1000.pt"):
        "1718c8c52dd8a9dad03738d4d625937c1fbba10be325b872ed446c7290fc11e1",
}
MIN_TORCH = (2, 10)


def torch_version_ok(version=None):
    v = (version or torch.__version__).split("+")[0].split(".")
    return tuple(int("".join(c for c in x if c.isdigit()) or 0) for x in v[:2]) >= MIN_TORCH


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_lens(path, repo, filename):
    want = LENS_SHA256.get((repo, filename))
    if want is None:
        raise RuntimeError(f"{repo}/{filename} has no reviewed sha256 in lens.LENS_SHA256; refusing to load it")
    got = sha256_file(path)
    if got != want:
        raise RuntimeError(f"{repo}/{filename}: sha256 {got} != reviewed {want}; refusing to load it")
    return path


def fetch_lens(repo, filename):
    """Download a third-party lens at its pinned revision and check its sha256."""
    if not torch_version_ok():
        raise RuntimeError(f"torch {torch.__version__} is older than 2.10.0; upgrade before loading third-party lens files")
    if repo not in LENS_REVISIONS:
        raise RuntimeError(f"{repo} has no reviewed revision in lens.LENS_REVISIONS")
    from huggingface_hub import hf_hub_download
    return verify_lens(hf_hub_download(repo, filename, revision=LENS_REVISIONS[repo]), repo, filename)


class Lens:
    def __init__(self, path, device="cuda", dtype=torch.bfloat16):
        # weights_only=True: the lens files come from a third-party repo, and a full
        # unpickle can run arbitrary code. Tensors, dicts, lists and strings load fine.
        try:
            d = torch.load(path, map_location="cpu", weights_only=True)
        except Exception as e:
            raise RuntimeError(
                f"{path} needs more than plain tensors/containers to load ({e}). "
                "Inspect it before loading with weights_only=False.") from e
        self.provenance = d.get("provenance", {})
        self.source_layers = [int(x) for x in d["source_layers"]]
        J = d["J"]
        if isinstance(J, dict):  # released files: {layer: [d, d]} per source layer
            missing = [l for l in self.source_layers if l not in J]
            if missing:
                raise ValueError(f"J is missing source layers {missing}")
            J = torch.stack([J[l] for l in self.source_layers])
        if J.shape[0] != len(self.source_layers):
            raise ValueError(f"J has {J.shape[0]} rows but {len(self.source_layers)} source layers")
        self.J = J.to(device=device, dtype=dtype)
        self.row = {l: i for i, l in enumerate(self.source_layers)}

    def transport(self, layer, h):
        """h: [..., d] hidden state at `layer` -> [..., d] in target-layer space."""
        return h.to(self.J.dtype) @ self.J[self.row[layer]].T


def find_norm_and_unembed(model):
    """Final RMSNorm and unembedding for Qwen3.5/3.6 (text or multimodal wrappers)."""
    unembed = model.get_output_embeddings()
    for path in ("model.norm", "model.language_model.norm", "language_model.model.norm",
                 "model.text_model.norm"):
        obj = model
        try:
            for part in path.split("."):
                obj = getattr(obj, part)
            return obj, unembed
        except AttributeError:
            continue
    raise AttributeError("could not find the final norm; add its path to find_norm_and_unembed")


@torch.no_grad()
def read(lens, hidden_states, layers, norm, unembed, hs_offset=1, identity=False):
    """Return {layer: probs [vocab]} at the last position.

    hidden_states: tuple from output_hidden_states=True (index 0 = embeddings).
    hs_offset=1 means source layer l is the output of block l. sanity.py checks
    this convention. identity=True gives the plain logit lens (baseline).
    """
    out = {}
    for l in layers:
        h = hidden_states[l + hs_offset][0, -1]
        t = h if identity else lens.transport(l, h)
        logits = unembed(norm(t.to(unembed.weight.dtype).unsqueeze(0))).float()[0]
        out[l] = torch.softmax(logits, dim=-1)
    return out
