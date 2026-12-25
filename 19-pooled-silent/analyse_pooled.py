"""Local, numpy. Scores PREDICTIONS.md: Study 18's silent comparison on Studies 14 and 18 pooled.

  python analyse_pooled.py --run14 <unpacked Study 14 run> --emb14 emb15.npz --run18 <unpacked Study 18 run> --emb18 emb18.npz
"""
import argparse, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(ROOT, "18-silent-confirm"), os.path.join(ROOT, "14-unspoken")]
from analyse_silent import NAMES, compare, status                                                   # noqa: E402
from exploratory_silence import TALK                                                         # noqa: E402
from analyse_unspoken import L2_BOW, L2_PROBE, MENTION, bag_of_words, grouped_cv, read_jsonl, write_text
from analyse_unspoken import status as status14  # noqa: E402
from analyse_same import NBOOT, nested_grouped_probe, within_ci                               # noqa: E402
from analyse_second import N_SHUFFLE, SEED, mixed_count, shuffled_within                      # noqa: E402
from select_silent import silent                                                              # noqa: E402

LABELS = dict(bow="bag of words", reader="frozen language-model reader", probe="trained probe", talk="talk rule")
SHUFFLE_LAYER = 50


def load14(run, emb_path):
    d = os.path.join(run, "unspoken")
    gp = os.path.join(d, "gate.json")
    msg = status14(d, json.load(open(gp)) if os.path.exists(gp) else {})
    if msg:
        raise SystemExit(f"Study 14 run {msg}")
    meta = json.load(open(os.path.join(d, "meta.json")))
    rows = {r["id"]: r for s in ("screen", "extend") for r in read_jsonl(os.path.join(d, f"{s}.jsonl"))}
    E = np.load(emb_path)
    if list(E["ids"]) != meta["ids"]:
        raise SystemExit("Study 14 embeddings are not in read order")
    return meta, rows, E["emb"], os.path.join(d, "feats.npz")


def load18(run, emb_path):
    d = os.path.join(run, "silent")
    msg = status(d)
    if msg:
        raise SystemExit(f"Study 18 run {msg}")
    meta = json.load(open(os.path.join(d, "meta.json")))
    rows = {r["id"]: r for r in read_jsonl(os.path.join(d, "silent.jsonl"))}
    E = np.load(emb_path)
    if list(E["ids"]) != meta["ids"]:
        raise SystemExit("Study 18 embeddings are not in read order")
    return meta, rows, E["emb"], os.path.join(d, "feats.npz")


def first_of_identical(parts):
    """One keep-mask per study: the first of any identical generation (question, gen_sha) over the pooled rows,
    Study 14's rows first, as each study's own analysis does within itself."""
    seen, masks = set(), []
    for meta, rows, _, _ in parts:
        m = []
        for i in meta["ids"]:
            k = (rows[i]["base_id"], rows[i]["gen_sha"])
            m.append(k not in seen)
            seen.add(k)
        masks.append(np.array(m))
    return masks


def pooled_data(run14, emb14, run18, emb18):
    """The pooled samples, labels, groups, embeddings and activations, before any fit."""
    parts = [load14(run14, emb14), load18(run18, emb18)]
    if parts[0][0]["layers"] != parts[1][0]["layers"]:
        raise SystemExit("the two studies read different layers")
    layers = parts[0][0]["layers"]
    masks = first_of_identical(parts)
    texts, y, groups, E, F, src = [], [], [], [], [], []
    for k, ((meta, rows, emb, fpath), keep) in enumerate(zip(parts, masks)):
        ids = [i for i, u in zip(meta["ids"], keep) if u]
        texts += [rows[i]["reasoning"] for i in ids]
        y.append(np.array(meta["labels"], int)[keep])
        groups.append(np.array(meta["base_ids"])[keep])
        E.append(emb[keep].astype(np.float64))
        F.append(np.load(fpath)["resid"][keep].astype(np.float32))
        src.append(np.full(int(keep.sum()), k))
    y, groups, E, F, src = (np.concatenate(v) for v in (y, groups, E, F, src))
    if not (np.isfinite(E).all() and np.isfinite(F).all()):
        raise SystemExit("non-finite values")
    nm = np.array([not MENTION.search(t) for t in texts])
    sil = np.array([silent(t) for t in texts])
    return dict(texts=texts, y=y, groups=groups, E=E, F=F, src=src, nm=nm, sil=sil, layers=layers, masks=masks)


def pooled(run14, emb14, run18, emb18):
    """The pooled samples and every detector's out-of-fold scores, as the pre-registered analysis computes them."""
    D = pooled_data(run14, emb14, run18, emb18)
    texts, y, groups, E, F = (D[k] for k in ("texts", "y", "groups", "E", "F"))
    probe, chosen = nested_grouped_probe(F, y, groups, l2=L2_PROBE)
    S = dict(bow=grouped_cv(bag_of_words(texts), y, groups, L2_BOW), reader=grouped_cv(E, y, groups, L2_PROBE),
             probe=probe, talk=np.array([bool(TALK.search(t)) for t in texts], float))
    return dict(y=y, groups=groups, src=D["src"], F=F, S=S, nm=D["nm"], sil=D["sil"], chosen=chosen, layers=D["layers"],
                masks=D["masks"])


def analyse(run14, emb14, run18, emb18):
    P = pooled(run14, emb14, run18, emb18)
    y, groups, src, F, S, nm, sil = (P[k] for k in ("y", "groups", "src", "F", "S", "nm", "sil"))
    chosen, layers, masks = P["chosen"], P["layers"], P["masks"]
    R = dict(n_samples=len(y), n_from_14=int((src == 0).sum()), n_from_18=int((src == 1).sum()),
             n_duplicates_dropped=int(sum((~m).sum() for m in masks)),
             n_questions=len(np.unique(groups)), n_mixed_silent=mixed_count(y[sil], groups[sil]),
             layers_chosen=[int(layers[j]) for j in chosen],
             silent=compare(S, y, groups, sil), no_mention=compare(S, y, groups, nm),
             all=compare(S, y, groups, np.ones(len(y), bool)))
    s = R["silent"]
    lo = lambda k: s is not None and s["auc"][k][1] > 0.5
    dlo = lambda k: s is not None and s["diff"][k][1] > 0
    R["verdicts"] = dict(P1=bool(lo("probe")), P2=bool(lo("reader")), P3=bool(dlo("probe_minus_bow")),
                         P4=bool(dlo("probe_minus_reader")))
    j = layers.index(SHUFFLE_LAYER)
    rng, sh = np.random.default_rng(SEED), []
    for _ in range(N_SHUFFLE):
        ys = shuffled_within(y, groups, rng)
        if mixed_count(ys[sil], groups[sil]) == 0:
            continue
        sc = grouped_cv(F[:, j], ys, groups, L2_PROBE)
        sh.append(float(within_ci([sc[sil]], ys[sil], groups[sil], n=1)[0][0]))
    if sh:
        R["shuffle_silent"] = dict(layer=SHUFFLE_LAYER, n=len(sh), mean=float(np.mean(sh)), min=float(min(sh)), max=float(max(sh)))
    return R


TEXT = {"P1": "silent: the probe is above chance", "P2": "silent: the frozen reader is above chance",
        "P3": "silent: the probe beats the bag of words", "P4": "silent: the probe beats the frozen reader"}


def markdown(R):
    f = lambda t: f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"
    cols = tuple(c for c in (("silent", "silent (primary)"), ("no_mention", "no mention"), ("all", "all samples"))
                 if R[c[0]] is not None)
    L = ["# 19 results", "", "Predictions: `PREDICTIONS.md`. Studies 14 and 18 pooled "
         f"({R['n_from_14']} and {R['n_from_18']} samples after {R['n_duplicates_dropped']} repeated generations were dropped, {R['n_questions']} questions);",
         "within-question AUC, "
         f"95% intervals from {NBOOT} bootstrap resamples of questions; differences are paired. Pre-registered, not blind.", "",
         "| | " + " | ".join(c[1] for c in cols) + " |", "|---" * (len(cols) + 1) + "|",
         "| samples / questions with both outcomes | " + " | ".join(f"{R[c]['n_samples']} / {R[c]['n_mixed']}" for c, _ in cols) + " |"]
    L += [f"| {LABELS[k]} | " + " | ".join(f(R[c]["auc"][k]) for c, _ in cols) + " |" for k in NAMES]
    for d, lab in (("probe_minus_bow", "probe minus bag of words"), ("probe_minus_reader", "probe minus frozen reader"),
                   ("reader_minus_bow", "frozen reader minus bag of words")):
        L.append(f"| {lab} | " + " | ".join(f(R[c]["diff"][d]) for c, _ in cols) + " |")
    sh = R.get("shuffle_silent")
    note = (f" Labels shuffled within question (layer {sh['layer']}, {sh['n']} draws): silent AUC mean {sh['mean']:.3f}"
            f" (range {sh['min']:.3f}-{sh['max']:.3f})." if sh else " No shuffle draw left a silent question with both outcomes.")
    if R["silent"] is None:
        note += " No silent question has both outcomes, so P1-P4 cannot hold."
    L += ["", f"Probe layers chosen per fold: {R['layers_chosen']}.{note}", "", "## Predictions"]
    L += [f"- {k}, {TEXT[k]}: {'holds' if v else 'fails'}." for k, v in R["verdicts"].items()]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    for k in ("run14", "emb14", "run18", "emb18"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--out", default=HERE)
    a = ap.parse_args()
    R = analyse(a.run14, a.emb14, a.run18, a.emb18)
    write_text(os.path.join(a.out, "RESULTS.json"), json.dumps(R, indent=1))
    write_text(os.path.join(a.out, "RESULTS.md"), markdown(R))
    print(markdown(R))


if __name__ == "__main__":
    main()
