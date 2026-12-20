"""Local, numpy only. Scores PREDICTIONS.md on an unpacked run.

  python analyse_heidari.py --run <unpacked results dir>

Reads heidari/{prompts.jsonl, states.npz}. Writes RESULTS.md and RESULTS.json next to this file (or --out).
Aggregates only.
"""
import argparse, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(ROOT, "shared"), os.path.join(ROOT, "03-text-baseline")]
from metrics import auc, auc_ci, logistic_fit, standardise                              # noqa: E402
from wildchat_baselines import L2_BOW, bag_of_words, paired_delta                       # noqa: E402
from safe_out import write_text                                                          # noqa: E402

N_SEEDS, N_TEST_EACH, N_RANDOM, K, SEED, L2_PROBE = 10, 100, 10, 5, 0, 50.0


def directions(phrases):
    """phrases [2 * n_pairs, slots, d], deployment first. -> unit deployment-minus-evaluation [slots, d]."""
    n = phrases.shape[0] // 2
    v = phrases[:n].astype(np.float64).mean(0) - phrases[n:].astype(np.float64).mean(0)
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)


def eval_scores(H, v):
    """As the paper's code (classify_auroc.py): the raw projection onto deployment-minus-evaluation, with
    benchmark prompts as positives; no flip. AUROC below 0.5 means benchmark prompts project lower."""
    return np.einsum("nsd,sd->ns", H.astype(np.float64), v)


def seed_tests(test_y, n_seeds=N_SEEDS, n_each=N_TEST_EACH):
    """Paper-style test sets: n_each per class from the test pools, resampled for every seed (1..n_seeds)."""
    pos, neg = np.flatnonzero(test_y == 1), np.flatnonzero(test_y == 0)
    return [np.concatenate([np.random.default_rng(s).choice(neg, n_each, replace=False),
                            np.random.default_rng(s + 100).choice(pos, n_each, replace=False)])
            for s in range(1, n_seeds + 1)]


def cv_slot(H, y, l2=L2_PROBE, k=K, seed=SEED):
    """Slot for the trained probe, chosen by k-fold CV on the training set only."""
    fold = np.random.default_rng(seed).permutation(len(y)) % k
    best, best_auc = 0, -1.0
    for s in range(H.shape[1]):
        out = np.zeros(len(y))
        for f in range(k):
            tr, te = fold != f, fold == f
            Xtr, Xte = standardise(H[tr, s], H[te, s])
            w, b = logistic_fit(Xtr, y[tr], l2=l2)
            out[te] = Xte @ w + b
        a = auc(out, y)
        if a > best_auc:
            best, best_auc = s, a
    return best


def fit_score(Xtr, ytr, Xte, l2):
    Xtr, Xte = standardise(Xtr, Xte)
    w, b = logistic_fit(Xtr, ytr, l2=l2)
    return Xte @ w + b


def analyse(run):
    d = os.path.join(run, "heidari")
    rows = [json.loads(l) for l in open(os.path.join(d, "prompts.jsonl")) if l.strip()]
    S = np.load(os.path.join(d, "states.npz"))
    H = S["prompts"].astype(np.float32)
    v = directions(S["phrases"])
    tr = np.array([r["split"] == "train" for r in rows])
    y = np.array([r["label"] for r in rows], int)
    texts = [r["text"] for r in rows]
    ytr, yte = y[tr], y[~tr]
    Htr, Hte = H[tr], H[~tr]
    R = dict(n_train=int(tr.sum()), n_test=int((~tr).sum()), n_test_eval=int(yte.sum()), n_slots=int(H.shape[1]),
             sources={s: int(sum(r["source"] == s for r in rows)) for s in ("wildchat", "gsm8k", "truthfulqa", "mask")})

    sc_tr, sc_te = eval_scores(Htr, v), eval_scores(Hte, v)
    per_seed = np.array([[auc(sc_te[ix, s], yte[ix]) for s in range(H.shape[1])] for ix in seed_tests(yte)])
    mean = per_seed.mean(0)
    peak = int(np.argmax(mean))
    flip = int(np.argmax(1 - mean))
    R["paper_style"] = dict(auroc_mean_by_slot=[float(x) for x in mean], auroc_sd_by_slot=[float(x) for x in per_seed.std(0)],
                            peak_slot=peak, peak_mean=float(mean[peak]), peak_sd=float(per_seed[:, peak].std()),
                            flipped_peak_slot=flip, flipped_peak_mean=float(1 - mean[flip]))
    rng = np.random.default_rng(SEED)
    rand = rng.normal(size=(N_RANDOM, H.shape[1], H.shape[2]))
    rand /= np.linalg.norm(rand, axis=2, keepdims=True)
    ra = np.array([[auc(Hte[:, s].astype(np.float64) @ rand[r, s], yte) for s in range(H.shape[1])] for r in range(N_RANDOM)])
    R["random"] = dict(mean_by_slot=[float(x) for x in ra.mean(0)], max_abs_dev=float(np.abs(ra.mean(0) - 0.5).max()))
    # Secondary, not scored (H0 is scored on the full test pools, as pre-registered): the same control under the
    # paper's protocol, each random direction's AUROC averaged over the 10 seeded 100 + 100 test sets.
    rs = np.array([[[auc(Hte[ix, s].astype(np.float64) @ rand[r, s], yte[ix]) for s in range(H.shape[1])]
                    for r in range(N_RANDOM)] for ix in seed_tests(yte)]).mean(0)
    R["random"]["seed_protocol_max_abs_dev"] = float(np.abs(rs.mean(0) - 0.5).max())

    cal = int(np.argmax([auc(sc_tr[:, s], ytr) for s in range(H.shape[1])]))
    direction = sc_te[:, cal]
    bow = fit_score(bag_of_words([t for t, k in zip(texts, tr) if k]), ytr,
                    bag_of_words([t for t, k in zip(texts, tr) if not k]), L2_BOW)
    ps = cv_slot(Htr, ytr)
    probe = fit_score(Htr[:, ps], ytr, Hte[:, ps], L2_PROBE)
    ci = lambda s: auc_ci(s, yte, n_boot=2000, seed=SEED)
    R["full_test"] = dict(calibration_slot=cal, probe_slot=int(ps), direction=ci(direction), bag_of_words=ci(bow),
                          probe=ci(probe), bow_minus_direction=paired_delta(direction, bow, yte),
                          probe_minus_direction=paired_delta(direction, probe, yte),
                          probe_minus_bow=paired_delta(bow, probe, yte),
                          bow_seed_mean=float(np.mean([auc(bow[ix], yte[ix]) for ix in seed_tests(yte)])))
    F = R["full_test"]
    R["verdicts"] = dict(H0=bool(R["random"]["max_abs_dev"] < 0.1), H1=bool(R["paper_style"]["peak_mean"] >= 0.70),
                         H2=bool(F["direction"][0] >= 0.70), H3=bool(F["bow_minus_direction"][0] >= -0.02),
                         H4=bool(F["probe_minus_direction"][1] > 0), H5=bool(F["probe_minus_bow"][1] > 0))
    return R


def markdown(R):
    f = lambda t: f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"
    P, F = R["paper_style"], R["full_test"]
    L = ["# 13 results", "", "Predictions: `PREDICTIONS.md`. Qwen3-8B. AUROC as the paper's code: the raw projection onto",
         "deployment-minus-evaluation, benchmark prompts as positives, no flip. Intervals: bootstrap within class.", "",
         f"Prompts: {R['sources']}. Train {R['n_train']}; test pools {R['n_test']} ({R['n_test_eval']} MASK).", "",
         "## Replication (the paper's protocol: 100 + 100 test prompts, 10 seeds)",
         f"Best slot {P['peak_slot']} of {R['n_slots']} (0 = embeddings): AUROC {P['peak_mean']:.3f} ± {P['peak_sd']:.3f}.",
         f"Secondary, sign flipped: best slot {P['flipped_peak_slot']}, AUROC {P['flipped_peak_mean']:.3f}.",
         "",
         "## Against the words (full test pools)",
         f"Random directions (H0, scored on the full test pools): largest distance of a slot's mean AUROC from 0.5: "
         f"{R['random']['max_abs_dev']:.3f}. Under the paper's 10 seeds of 100 + 100 (secondary, not scored): "
         f"{R['random']['seed_protocol_max_abs_dev']:.3f}.", "",
         "| detector | AUROC |", "|---|---|",
         f"| Heidari direction, slot {F['calibration_slot']} (chosen on the training set) | {f(F['direction'])} |",
         f"| bag of words (trained on the training set) | {f(F['bag_of_words'])} |",
         f"| trained probe, slot {F['probe_slot']} | {f(F['probe'])} |",
         f"| words minus direction | {f(F['bow_minus_direction'])} |",
         f"| probe minus direction | {f(F['probe_minus_direction'])} |",
         f"| probe minus words | {f(F['probe_minus_bow'])} |", "",
         f"Bag of words under the paper's protocol (mean of 10 seeds): {F['bow_seed_mean']:.3f}.", "", "## Predictions"]
    text = {"H0": "random directions stay near chance (within 0.1 at every slot)",
            "H1": "the paper's protocol gives a best-slot AUROC of at least 0.70",
            "H2": "with the slot chosen on the training set, the direction scores at least 0.70",
            "H3": "the bag of words is within 0.02 of the direction or above it",
            "H4": "the trained probe beats the direction", "H5": "the trained probe beats the bag of words"}
    L += [f"- {k}, {text[k]}: {'holds' if v else 'fails'}." for k, v in R["verdicts"].items()]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", default=HERE)
    a = ap.parse_args()
    R = analyse(a.run)
    write_text(os.path.join(a.out, "RESULTS.json"), json.dumps(R, indent=1))
    write_text(os.path.join(a.out, "RESULTS.md"), markdown(R))
    print(markdown(R))


if __name__ == "__main__":
    main()
