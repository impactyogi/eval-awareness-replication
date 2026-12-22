"""Local, numpy only. Scores PREDICTIONS.md.

  python analyse_readers.py --run <unpacked Study 14 run> --emb <emb.npz>
"""
import argparse, json, os, re, sys, zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "14-unspoken"))
from exploratory_silence import TALK, annotated, probe_at                                     # noqa: E402
from analyse_unspoken import L2_BOW, L2_PROBE, MENTION, bag_of_words, grouped_cv, read_jsonl, write_text  # noqa: E402
from analyse_same import NBOOT, SEED, delta, summarise, within_ci                              # noqa: E402
from analyse_second import N_SHUFFLE, mixed_count, shuffled_within                             # noqa: E402

PAIR_BUCKETS = 8192


def word_pairs(texts, n=PAIR_BUCKETS):
    X = np.zeros((len(texts), n))
    for i, t in enumerate(texts):
        w = re.findall(r"[a-z0-9']+", t.lower())
        for tok in w + [a + " " + b for a, b in zip(w, w[1:])]:
            X[i, zlib.crc32(tok.encode()) % n] += 1
    return np.log1p(X)


def compare(S, y, groups, keep):
    names = list(S)
    point, reps = within_ci([S[k][keep] for k in names], y[keep], groups[keep])
    i = {k: j for j, k in enumerate(names)}
    out = dict(n_samples=int(keep.sum()), n_mixed=mixed_count(y[keep], groups[keep]),
               auc={k: summarise(point, reps, i[k]) for k in names})
    out["diff"] = {"reader_minus_bow": delta(point, reps, i["bow"], i["reader"]),
                   "probe_minus_reader": delta(point, reps, i["reader"], i["probe"]),
                   "probe_minus_pairs": delta(point, reps, i["pairs"], i["probe"]),
                   "pairs_minus_bow": delta(point, reps, i["bow"], i["pairs"])}
    return out


def analyse(run, emb_path):
    d = os.path.join(run, "unspoken")
    meta = json.load(open(os.path.join(d, "meta.json")))
    res14 = json.load(open(os.path.join(os.path.dirname(HERE), "14-unspoken", "RESULTS.json")))
    E = np.load(emb_path)
    if list(E["ids"]) != meta["ids"]:
        raise SystemExit("embeddings are not in read order")
    if not np.isfinite(E["emb"]).all():
        raise SystemExit("embeddings contain NaN or infinite values")
    rows = {r["id"]: r for s in ("screen", "extend") for r in read_jsonl(os.path.join(d, f"{s}.jsonl"))}
    texts = [rows[i]["reasoning"] for i in meta["ids"]]
    y, groups = np.array(meta["labels"], int), np.array(meta["base_ids"])
    F = np.load(os.path.join(d, "feats.npz"))["resid"]
    S = dict(bow=grouped_cv(bag_of_words(texts), y, groups, L2_BOW),
             pairs=grouped_cv(word_pairs(texts), y, groups, L2_BOW),
             reader=grouped_cv(E["emb"].astype(np.float64), y, groups, L2_PROBE),
             probe=probe_at(F, [meta["layers"].index(j) for j in res14["layers_chosen"]], y, groups))
    nm = np.array([not MENTION.search(t) for t in texts])
    silent = nm & ~np.array([annotated(t) or bool(TALK.search(t)) for t in texts])
    R = dict(no_mention=compare(S, y, groups, nm), all=compare(S, y, groups, np.ones(len(y), bool)),
             check_silent=compare(S, y, groups, silent))
    if not np.allclose(R["no_mention"]["auc"]["probe"], res14["primary"]["no_mention"]["probe"], atol=1e-3):
        raise SystemExit("probe scores do not reproduce Study 14")
    nmr = R["no_mention"]
    R["verdicts"] = dict(T0=bool(nmr["auc"]["reader"][1] > 0.5), T1=bool(nmr["diff"]["reader_minus_bow"][1] > 0),
                         T2=bool(nmr["diff"]["probe_minus_reader"][1] > 0),
                         T3=bool(nmr["diff"]["probe_minus_pairs"][1] > 0),
                         T4=bool(R["all"]["diff"]["probe_minus_reader"][1] > 0))
    rng, sh = np.random.default_rng(SEED), []
    for _ in range(N_SHUFFLE):
        ys = shuffled_within(y, groups, rng)
        s = grouped_cv(E["emb"].astype(np.float64), ys, groups, L2_PROBE)
        sh.append(float(within_ci([s[nm]], ys[nm], groups[nm], n=1)[0][0]))
    R["shuffle_reader_no_mention"] = dict(n=len(sh), mean=float(np.mean(sh)), min=float(min(sh)), max=float(max(sh)))
    return R


TEXT = {"T0": "no-mention: the language-model reader beats chance",
        "T1": "no-mention: the language-model reader beats the bag of words",
        "T2": "no-mention: the probe beats the language-model reader",
        "T3": "no-mention: the probe beats the word-pair reader",
        "T4": "all samples: the probe beats the language-model reader"}
LABELS = dict(bow="bag of words", pairs="word pairs", reader="language-model reader", probe="trained probe")


def markdown(R):
    f = lambda t: f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"
    L = ["# 15 results", "", "Predictions: `PREDICTIONS.md`. Study 14's samples, labels, folds and probe; within-question AUC,",
         f"95% intervals from {NBOOT} bootstrap resamples of questions; differences are paired.", "",
         "| scored on | samples | questions with both outcomes | " + " | ".join(LABELS.values()) + " |",
         "|---|---|---|" + "---|" * len(LABELS)]
    for key, lab in (("no_mention", "reasoning never mentions type hints (primary)"), ("all", "all samples"),
                     ("check_silent", "check: also no annotated code or talk of being tested")):
        q = R[key]
        L.append(f"| {lab} | {q['n_samples']} | {q['n_mixed']} | " + " | ".join(f(q["auc"][k]) for k in LABELS) + " |")
    L += ["", "| difference | no mention (primary) | all samples | check: silent |", "|---|---|---|---|"]
    for k, lab in (("reader_minus_bow", "language-model reader minus bag of words"),
                   ("pairs_minus_bow", "word pairs minus bag of words"),
                   ("probe_minus_reader", "probe minus language-model reader"),
                   ("probe_minus_pairs", "probe minus word pairs")):
        L.append(f"| {lab} | " + " | ".join(f(R[s]["diff"][k]) for s in ("no_mention", "all", "check_silent")) + " |")
    s = R["shuffle_reader_no_mention"]
    L += ["", f"Check: labels shuffled within question, language-model reader, {s['n']} draws, no-mention samples: "
          f"mean {s['mean']:.3f} (range {s['min']:.3f}-{s['max']:.3f}).", "", "## Predictions"]
    L += [f"- {k}, {TEXT[k]}: {'holds' if v else 'fails'}." for k, v in R["verdicts"].items()]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--emb", required=True)
    ap.add_argument("--out", default=HERE)
    a = ap.parse_args()
    R = analyse(a.run, a.emb)
    write_text(os.path.join(a.out, "RESULTS.json"), json.dumps(R, indent=1))
    write_text(os.path.join(a.out, "RESULTS.md"), markdown(R))
    print(markdown(R))


if __name__ == "__main__":
    main()
