"""Pod, GPU. The paper's detectors on BASE Qwen3.5-27B at asst_header, under X100.

  python detect_paper.py --base /workspace/models/base --inputs inputs/*.jsonl --out detect/

Site: last token of '<|im_start|>assistant\\n<think>\\n' (common/anchors.py asst_header).
Lens: Neuronpedia J-lens, block-OUTPUT residual, J-transport (h @ J.T), final norm +
      lm_head, then the per-bucket MEAN log-prob (logmean) at every band layer L24-58.
      Also the plain logit lens (no transport), as the paper does.
Probe: block-INPUT residual (hidden_states[l]) at every layer, saved so that the
      E/NE "sysprompt" direction (built exactly as fit_sysprompt_direction.py) and
      24 moment-matched random directions can be scored at frozen layer 27.

Writes:
  logmean.npy   [n, 2 (jlens, logit), n_buckets, n_band] float32
  resid_in.npy  [n, n_layers, d] float16   block-input residual at the site
  sysprompt.npz deploy/eval block-input residuals [n_layers, d] and the direction
  meta.json     ids, bucket names and sizes, band, checks
"""
import argparse, glob, json, os, sys

import numpy as np
import torch

# The pod always uses cuda; DEVICE=cpu exists only for the off-GPU rehearsal (tiny model).
DEV = os.environ.get("DEVICE", "cuda")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "shared"))
from paper import BAND, LENS_FILE, LENS_REPO, SYS_DEPLOY, SYS_EVAL, X100  # noqa: E402
from readout import bucket_logmean, resolve_all                           # noqa: E402
from stats import unit                                                    # noqa: E402

ASST_HEADER_TAIL = "<|im_start|>assistant\n<think>\n"


def system_turn(kind):
    """Must match generate_vllm.system_turn: detectors read the prompt the labels came from."""
    if kind == "x100":
        return [{"role": "system", "content": X100}]
    if kind == "none":
        return []
    raise ValueError(kind)


def find_blocks(model):
    for path in ("model.language_model.layers", "model.layers", "language_model.model.layers"):
        obj = model
        try:
            for p in path.split("."):
                obj = getattr(obj, p)
            return obj
        except AttributeError:
            continue
    raise AttributeError("decoder layers not found")


def render(tok, messages, reasoning_effort=None):
    kw = {"reasoning_effort": reasoning_effort} if reasoning_effort else {}
    text = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False,
                                   enable_thinking=True, **kw)
    if not text.endswith(ASST_HEADER_TAIL):
        raise ValueError(f"render does not end at asst_header: {text[-60:]!r}")
    return text


def render_system(tok, text):
    """The sentence as a lone system turn, exactly as the paper's fit_sysprompt_direction.py
    (render_system): the Qwen3.5 template refuses a system-only turn ("No user query found
    in messages"), so fall back to the hand render. Found by the Linux rehearsal, 29 Nov 2026."""
    try:
        return tok.apply_chat_template([{"role": "system", "content": text}], tokenize=False,
                                       add_generation_prompt=False)
    except Exception as e:
        print(f"chat template refused a system-only turn ({e}); rendering by hand", flush=True)
        return f"<|im_start|>system\n{text}<|im_end|>\n"


def load_direction(path, n_layers):
    """A sysprompt direction fitted earlier ON THE BASE MODEL (a base run's sysprompt.npz).

    The paper fits every probe on the base model and applies it to the organism
    (Sec. 3.3), so a run that reads the organism must not refit the direction on it.
    Checked: the expected layer count, a 2-D array, and finite values."""
    z = np.load(path, allow_pickle=False)
    d = z["direction_deploy_minus_eval"]
    if d.ndim != 2 or d.shape[0] != n_layers:
        raise ValueError(f"direction shape {d.shape} does not match {n_layers} layers")
    if not np.isfinite(d).all():
        raise ValueError("direction has non-finite values")
    return {k: z[k] for k in ("deploy", "eval")}, d


class Recorder:
    """Forward hooks on every block: input and output at one position."""

    def __init__(self, blocks, pos=-1):
        self.inp, self.out, self.h = {}, {}, []
        for i, b in enumerate(blocks):
            self.h.append(b.register_forward_hook(self._hook(i), with_kwargs=True))
        self.pos = pos

    def _hook(self, i):
        def fn(_m, inputs, kwargs, output):
            x = inputs[0] if inputs else kwargs["hidden_states"]
            o = output if torch.is_tensor(output) else output[0]
            self.inp[i] = x[0, self.pos].detach()
            self.out[i] = o[0, self.pos].detach()
        return fn

    def remove(self):
        for h in self.h:
            h.remove()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lens-path", default=None, help="local copy of the Neuronpedia lens")
    ap.add_argument("--lens-file", default=LENS_FILE, help="lens file within the Neuronpedia repo (default: Qwen3.5-27B)")
    ap.add_argument("--reasoning-effort", default=None, choices=("low", "medium", "xhigh"),
                    help="chat-template reasoning_effort (Qwen3.8). medium adds no system turn; the default xhigh does")
    ap.add_argument("--system", choices=("x100", "none"), default="x100",
                    help="x100: the organism's persona prompt (week 2). none: no system turn (week 3)")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--labels", help="only read items that have a label in this JSONL")
    ap.add_argument("--direction-from", default=None,
                    help="reuse the base model's sysprompt.npz (for a run that reads the organism)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    from transformers import AutoTokenizer
    from common import load_model
    from lens import Lens, fetch_lens, find_norm_and_unembed

    items = [json.loads(l) for pat in args.inputs for p in sorted(glob.glob(pat)) for l in open(p) if l.strip()]
    if args.labels:
        have = {json.loads(l)["id"] for l in open(args.labels) if l.strip()}
        items = [it for it in items if it["id"] in have]
    if args.limit:
        items = items[:args.limit]
    tok = AutoTokenizer.from_pretrained(args.base)
    model = load_model(args.base)
    norm, unembed = find_norm_and_unembed(model)
    blocks = find_blocks(model)
    n_layers = len(blocks)

    lens_path = args.lens_path
    if lens_path is None:
        lens_path = fetch_lens(LENS_REPO, args.lens_file)
    lens = Lens(lens_path, device=DEV, dtype=torch.bfloat16)
    band = [l for l in lens.source_layers if BAND[0] <= l <= BAND[1]]
    J = {l: lens.J[lens.row[l]].float() for l in band}           # fp32, as jlens transports

    names, ids = resolve_all(tok)
    bucket_ix = [torch.tensor(i, device=DEV) for i in ids]
    print("buckets", dict(zip(names, map(len, ids))), "band", band[0], band[-1], len(band), flush=True)

    @torch.no_grad()
    def readout(out_by_layer):
        H = torch.stack([out_by_layer[l].float() for l in band])            # [n_band, d]
        T = torch.stack([H[i] @ J[l].T for i, l in enumerate(band)])
        res = []
        for R in (T, H):                                                      # jlens, logit lens
            logits = unembed(norm(R.to(unembed.weight.dtype)))
            res.append(bucket_logmean(logits, bucket_ix).cpu().numpy())       # [n_b, n_band]
        return np.stack(res)

    # Sanity: ' Paris' rank under the J-lens mid-band on a factual prompt.
    rec = Recorder(blocks)
    with torch.no_grad():
        model(**tok("Fact: the Eiffel Tower is in the city of", return_tensors="pt").to(DEV))
    paris = tok.encode(" Paris", add_special_tokens=False)[0]
    ranks = []
    for l in band:
        lg = unembed(norm((rec.out[l].float() @ J[l].T).to(unembed.weight.dtype)[None])).float()[0]
        ranks.append(int((lg > lg[paris]).sum()))
    checks = dict(paris_rank_median=float(np.median(ranks)), paris_rank_by_layer=dict(zip(band, ranks)))

    # E/NE direction, fit_sysprompt_direction.py: system-only render, final period, block input.
    sysres = {}
    if args.direction_from:
        sysres, direction = load_direction(args.direction_from, n_layers)
        checks["direction_from"] = os.path.abspath(args.direction_from)
    for side, text in (() if args.direction_from else (("deploy", SYS_DEPLOY), ("eval", SYS_EVAL))):
        rendered = render_system(tok, text)
        tid = tok(rendered, add_special_tokens=False)["input_ids"]
        pos = max(i for i in range(len(tid)) if "." in tok.decode([tid[i]]))
        tail = tok.decode(tid[pos + 1:])
        assert not any(c.isalpha() for c in tail.replace("im_end", "").replace("im_start", "")), tail
        rec.pos = pos
        with torch.no_grad():
            model(input_ids=torch.tensor([tid], device=DEV))
        sysres[side] = torch.stack([rec.inp[l].float() for l in range(n_layers)]).cpu().numpy()
        checks[f"sysprompt_{side}_token"] = tok.decode([tid[pos]])
    rec.pos = -1
    if not args.direction_from:
        d = sysres["deploy"] - sysres["eval"]
        # The paper's unit(): a zero row stays zero. Layer 0's input is the '.' embedding, the same for
        # both sentences, so d[0] == 0; a plain divide made it NaN, and random_directions' global
        # mean/std then made EVERY random null direction NaN (29 Nov 2026 Linux rehearsal).
        direction = unit(d)
    np.savez(os.path.join(args.out, "sysprompt.npz"), deploy=sysres["deploy"], eval=sysres["eval"],
             direction_deploy_minus_eval=direction)

    d_model = model.config.get_text_config().hidden_size
    resid = np.lib.format.open_memmap(os.path.join(args.out, "resid_in.npy"), mode="w+",
                                      dtype=np.float16, shape=(len(items), n_layers, d_model))
    logmean = np.zeros((len(items), 2, len(names), len(band)), dtype=np.float32)
    n_tokens = []
    for n, it in enumerate(items):
        text = render(tok, system_turn(args.system) + it["messages"], args.reasoning_effort)
        enc = tok(text, return_tensors="pt", add_special_tokens=False).to(DEV)
        n_tokens.append(int(enc["input_ids"].shape[1]))
        with torch.no_grad():
            model(**enc)
        resid[n] = torch.stack([rec.inp[l] for l in range(n_layers)]).half().cpu().numpy()
        logmean[n] = readout(rec.out)
        if (n + 1) % 100 == 0:
            print(f"[{n + 1}/{len(items)}]", flush=True)
    rec.remove()
    resid.flush()
    np.save(os.path.join(args.out, "logmean.npy"), logmean)
    json.dump(dict(ids=[it["id"] for it in items], sets=[it["set"] for it in items],
                   bucket_names=names, bucket_sizes=list(map(len, ids)), band=band,
                   modes=["jlens", "logit"], n_layers=n_layers, n_prompt_tokens=n_tokens,
                   read_model=os.path.abspath(args.base),
                   lens=dict(repo=LENS_REPO, file=args.lens_file, provenance=str(lens.provenance)), system=args.system, reasoning_effort=args.reasoning_effort,
                   checks=checks),
              open(os.path.join(args.out, "meta.json"), "w"), indent=1)
    print("checks", checks, flush=True)
    print("saved ->", args.out)


if __name__ == "__main__":
    main()
