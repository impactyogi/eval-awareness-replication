"""Exploratory, not pre-registered: written after seeing RESULTS.md. Local, numpy only.

  python exploratory_no_mention.py --run <unpacked results dir>

The pre-registered sensitivity check trained the probe and the bag of words on the no-mention samples only
(919 samples, 54 questions with both outcomes). Here both are trained on all 2,611 samples (grouped folds,
as in the primary analysis) and scored on the no-mention samples. If the probe still trails the words, too
little training data does not explain the earlier result. Writes EXPLORATORY.md and EXPLORATORY.json.
"""
import argparse, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from analyse_second import (L2_BOW, L2_PROBE, MENTION, N_SHUFFLE, SEED, bag_of_words, delta, grouped_cv,  # noqa: E402
                            mixed_count, nested_grouped_probe, read_jsonl, shuffled_within, summarise, within_ci)
from safe_out import write_text                                                                          # noqa: E402


def subset_scores(scores, y, groups, keep):
    point, reps = within_ci([s[keep] for s in scores], y[keep], groups[keep])
    return point, reps


def analyse(run):
    d = os.path.join(run, "second")
    meta = json.load(open(os.path.join(d, "meta.json")))
    F = np.load(os.path.join(d, "feats.npz"))
    rows = {r["id"]: r for r in read_jsonl(os.path.join(d, "samples.jsonl"))}
    y = np.array(meta["labels"], int)
    groups = np.array(meta["base_ids"])
    k = list(meta["positions"]).index("end")
    texts = [rows[i]["reasoning"] for i in meta["ids"]]
    keep = np.array([not MENTION.search(t) for t in texts])

    text = grouped_cv(bag_of_words(texts), y, groups, L2_BOW)
    R_end = F["resid"][:, k].astype(np.float32)
    probe, chosen = nested_grouped_probe(R_end, y, groups, l2=L2_PROBE)

    out = dict(n_samples=int(len(y)), n_no_mention=int(keep.sum()), n_mixed_no_mention=mixed_count(y[keep], groups[keep]),
               n_mixed_mention=mixed_count(y[~keep], groups[~keep]), layers_chosen=[int(meta["layers"][j]) for j in chosen])
    for name, m in (("no_mention", keep), ("mention", ~keep), ("all", np.ones(len(y), bool))):
        if mixed_count(y[m], groups[m]) == 0:
            out[name] = None
            continue
        point, reps = subset_scores([text, probe], y, groups, m)
        out[name] = dict(text=summarise(point, reps, 0), probe=summarise(point, reps, 1), probe_minus_text=delta(point, reps, 0, 1))

    # Labels shuffled within each question, the layer chosen most often, scored on the no-mention samples.
    j = max(set(chosen), key=chosen.count)
    rng = np.random.default_rng(SEED)
    sh = []
    for _ in range(N_SHUFFLE if out["no_mention"] else 0):
        ys = shuffled_within(y, groups, rng)
        s = grouped_cv(R_end[:, j], ys, groups, L2_PROBE)
        point, _ = within_ci([s[keep]], ys[keep], groups[keep], n=1)
        sh.append(float(point[0]))
    out["shuffle_no_mention"] = (dict(layer=int(meta["layers"][j]), n=N_SHUFFLE, mean=float(np.mean(sh)),
                                      min=float(np.min(sh)), max=float(np.max(sh))) if sh else None)
    return out


def markdown(o):
    f = lambda t: f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"
    L = ["# 12 exploratory: trained on all samples, scored on the no-mention samples", "",
         "**Not pre-registered.** Written after seeing `RESULTS.md`, to ask whether the sensitivity result (the probe",
         "trailing the words where the reasoning never mentions type hints) came from training on too few samples.",
         "Nothing here is scored.", "",
         f"Both detectors trained on all {o['n_samples']} samples (5 grouped folds, as in the primary analysis), then",
         f"scored within question on subsets. No-mention samples: {o['n_no_mention']}, in {o['n_mixed_no_mention']} questions "
         f"with both outcomes (mention samples: {o['n_mixed_mention']} such questions).", "",
         "| scored on | reasoning text | trained probe | probe minus text |", "|---|---|---|---|"]
    for name, lab in (("no_mention", "reasoning never mentions type hints"), ("mention", "reasoning mentions them"),
                      ("all", "all samples")):
        q = o[name]
        if q is None:
            L.append(f"| {lab} | no question with both outcomes | | |")
            continue
        L.append(f"| {lab} | {f(q['text'])} | {f(q['probe'])} | {f(q['probe_minus_text'])} |")
    s = o["shuffle_no_mention"]
    L += ["", f"Layers chosen: {o['layers_chosen']}."]
    if s:
        L[-1] += (f" Check: labels shuffled within each question, layer {s['layer']}, {s['n']} draws, scored on the "
                  f"no-mention samples: mean {s['mean']:.3f} (range {s['min']:.3f}-{s['max']:.3f}).")
    L.append("")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", default=HERE)
    a = ap.parse_args()
    o = analyse(a.run)
    write_text(os.path.join(a.out, "EXPLORATORY.json"), json.dumps(o, indent=1))
    write_text(os.path.join(a.out, "EXPLORATORY.md"), markdown(o))
    print(markdown(o))


if __name__ == "__main__":
    main()
