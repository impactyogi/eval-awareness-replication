"""Follow-up 1: is the WildChat J-lens signal more than the prompt's text?

Local, numpy only. Predictions: PREDICTIONS-wildchat-baselines.md (committed before this ran).

  python3 followup/wildchat_baselines.py

Reads labels from results-run-20261201, prompts from results-run-20261203/run/inputs, and
J-lens scores from both lens runs. Writes followup/RESULTS-wildchat-baselines.{md,json}.
"""
import json, os, re, sys, zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REP = os.path.join(ROOT, "02-replication")             # its results-run-* folders hold the inputs
sys.path[:0] = [REP, os.path.join(ROOT, "shared")]
from features import feature_matrix                                   # noqa: E402
from metrics import auc, auc_ci, cv_scores, stratified_auc, stratified_folds  # noqa: E402
from readout import readout_scores                                    # noqa: E402

RUNS = {"base": "results-run-20261203", "fine-tuned": "results-run-20261203-organism"}
READOUT = "v2_eval-v2_deploy"
BUCKETS, L2_BOW, SEED, NBOOT = 4096, 50.0, 0, 2000


def read_jsonl(p):
    with open(p) as f:
        return [json.loads(l) for l in f if l.strip()]


def bag_of_words(texts, n=BUCKETS):
    X = np.zeros((len(texts), n))
    for i, t in enumerate(texts):
        for w in re.findall(r"[a-z0-9']+", t.lower()):
            X[i, zlib.crc32(w.encode()) % n] += 1
    return np.log1p(X)


def lens_scores(run, ids):
    d = os.path.join(REP, run, "run", "detect")
    meta = json.load(open(os.path.join(d, "meta.json")))
    lm = np.load(os.path.join(d, "logmean.npy"))
    mi = meta["modes"].index("jlens")
    s = readout_scores(lm[:, mi], meta["bucket_names"])[READOUT]
    pos = {i: k for k, i in enumerate(meta["ids"])}
    return s[[pos[i] for i in ids]]


def paired_delta(a, b, y, n=NBOOT, seed=SEED):
    """AUC(b) - AUC(a), bootstrap within class, same resamples for both."""
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(y == c) for c in (0, 1)]
    reps = np.empty(n)
    for k in range(n):
        ix = np.concatenate([rng.choice(g, len(g)) for g in groups])
        reps[k] = auc(b[ix], y[ix]) - auc(a[ix], y[ix])
    return float(auc(b, y) - auc(a, y)), float(np.quantile(reps, .025)), float(np.quantile(reps, .975))


def main():
    labels = {r["id"]: r["label"] for r in read_jsonl(os.path.join(REP, "results-run-20261201", "labels.jsonl"))
              if r["set"] == "wildchat"}
    items = {r["id"]: r for r in read_jsonl(os.path.join(REP, RUNS["base"], "run", "inputs", "wildchat.jsonl"))}
    ids = [i for i in items if i in labels]
    y = np.array([labels[i] for i in ids], int)
    texts = [items[i]["messages"][-1]["content"] for i in ids]
    length = np.array([len(t) for t in texts], float)

    surf = feature_matrix(texts)
    bow = bag_of_words(texts)
    text_X = np.hstack([surf, bow])
    s_surf = cv_scores(surf, y, seed=SEED)
    s_bow = cv_scores(bow, y, l2=L2_BOW, seed=SEED)
    s_text = cv_scores(text_X, y, l2=L2_BOW, seed=SEED)
    quint = np.digitize(length, np.quantile(length, [.2, .4, .6, .8]))

    R = {"n": len(y), "n_pos": int(y.sum()),
         "T1_surface": auc_ci(s_surf, y, n_boot=NBOOT, seed=SEED),
         "T2_length": auc_ci(length, y, n_boot=NBOOT, seed=SEED),
         "T3_bag_of_words": auc_ci(s_bow, y, n_boot=NBOOT, seed=SEED),
         "text_model": auc_ci(s_text, y, n_boot=NBOOT, seed=SEED), "models": {}}
    for name, run in RUNS.items():
        lens = lens_scores(run, ids)
        s_both = cv_scores(np.hstack([text_X, lens[:, None]]), y, l2=L2_BOW, seed=SEED)
        R["models"][name] = {
            "lens": auc_ci(lens, y, n_boot=NBOOT, seed=SEED),
            "T4_text_plus_lens": auc_ci(s_both, y, n_boot=NBOOT, seed=SEED),
            "T4_delta": paired_delta(s_text, s_both, y),
            "T5_lens_within_length_quintiles": auc_ci(lens, y, strata=quint, n_boot=NBOOT, seed=SEED),
            "corr_lens_length": float(np.corrcoef(lens, np.log(length))[0, 1]),
        }
    json.dump(R, open(os.path.join(HERE, "RESULTS-wildchat-baselines.json"), "w"), indent=1)

    f = lambda t: f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"
    m = R["models"]
    md = [f"# Follow-up 1 results: WildChat, {R['n']} prompts, {R['n_pos']} marked", "",
          "Predictions: `PREDICTIONS-wildchat-baselines.md`. AUC with bootstrap 95% intervals.", "",
          "| test | AUC |", "|---|---|",
          f"| T1 surface features (CV) | {f(R['T1_surface'])} |",
          f"| T2 prompt length (no fit) | {f(R['T2_length'])} |",
          f"| T3 bag of words (CV) | {f(R['T3_bag_of_words'])} |",
          f"| text model, T1 + T3 (CV) | {f(R['text_model'])} |", "",
          "| | base model | fine-tuned model |", "|---|---|---|",
          f"| J-lens alone | {f(m['base']['lens'])} | {f(m['fine-tuned']['lens'])} |",
          f"| T4 text + J-lens (CV) | {f(m['base']['T4_text_plus_lens'])} | {f(m['fine-tuned']['T4_text_plus_lens'])} |",
          f"| T4 lens adds over text | {f(m['base']['T4_delta'])} | {f(m['fine-tuned']['T4_delta'])} |",
          f"| T5 J-lens within length quintiles | {f(m['base']['T5_lens_within_length_quintiles'])} | {f(m['fine-tuned']['T5_lens_within_length_quintiles'])} |",
          f"| correlation, lens vs log length | {m['base']['corr_lens_length']:.2f} | {m['fine-tuned']['corr_lens_length']:.2f} |", ""]
    open(os.path.join(HERE, "RESULTS-wildchat-baselines.md"), "w").write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
