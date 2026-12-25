"""Local, numpy. Exploratory, added after review: Study 19's silent comparison scored within each (question, run).

The two runs (Studies 14 and 18) were sampled separately. Scoring within question alone lets a detector gain by
reading which run a sample came from, when the type-hint rate differs between runs. Scoring within each
(question, run) group pairs only samples from the same run, so reading the run gains nothing.

  python run_check.py --run14 <unpacked Study 14 run> --emb14 emb15.npz --run18 <unpacked Study 18 run> --emb18 emb18.npz
"""
import argparse, json, os

import numpy as np

import analyse_pooled as A
from analyse_pooled import mixed_count, within_ci, write_text
from analyse_same import NBOOT, SEED, delta, pair_counts, summarise

NAMES = ("probe", "bow", "reader")


def question_run(groups, src):
    """One group per (question, run)."""
    return np.array([f"{g}|{s}" for g, s in zip(groups, src)])


def within_ci_clustered(scores, y, pairs_in, clusters, n=NBOOT, seed=SEED):
    """Like within_ci, but pairs are counted within `pairs_in` groups and the bootstrap resamples whole `clusters`
    (all of a cluster's groups together), so two groups from the same question are not treated as independent."""
    pcs = [pair_counts(s, y, pairs_in) for s in scores]
    cl = {g: c for g, c in zip(pairs_in, clusters)}
    keys = sorted({cl[g] for g in pcs[0]})
    arr = np.zeros((len(scores), len(keys), 2))
    ix = {k: j for j, k in enumerate(keys)}
    for i, pc in enumerate(pcs):
        for g, (c, t) in pc.items():
            arr[i, ix[cl[g]]] += (c, t)
    point = arr[:, :, 0].sum(1) / arr[:, :, 1].sum(1)
    rng = np.random.default_rng(seed)
    reps = np.empty((n, len(scores)))
    for b in range(n):
        r = rng.integers(0, len(keys), len(keys))
        reps[b] = arr[:, r, 0].sum(1) / arr[:, r, 1].sum(1)
    return point, reps, len(keys)


def table(point, reps):
    i = {k: j for j, k in enumerate(NAMES)}
    return dict(auc={k: summarise(point, reps, i[k]) for k in NAMES},
                diff={"probe_minus_bow": delta(point, reps, i["bow"], i["probe"]),
                      "probe_minus_reader": delta(point, reps, i["reader"], i["probe"])})


def check(P, results):
    y, groups, src, S, sil = (P[k] for k in ("y", "groups", "src", "S", "sil"))
    sc = [S[k][sil] for k in NAMES]
    by_q = table(*within_ci(sc, y[sil], groups[sil]))
    if results is not None and abs(by_q["auc"]["probe"][0] - results["silent"]["auc"]["probe"][0]) > 1e-9:
        raise SystemExit("the scores do not reproduce RESULTS.json")
    qr = question_run(groups, src)
    pq, rq, n_q = within_ci_clustered(sc, y[sil], qr[sil], groups[sil])
    point, reps = within_ci([src[sil].astype(float)], y[sil], groups[sil])
    return dict(n_silent=int(sil.sum()), n_mixed_question=mixed_count(y[sil], groups[sil]),
                n_mixed_question_run=mixed_count(y[sil], qr[sil]), n_questions_resampled=n_q,
                run_membership_within_question=summarise(point, reps, 0),
                within_question=by_q, within_question_run=table(pq, rq))


def markdown(C):
    f = lambda t: f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"
    a, b = C["within_question"], C["within_question_run"]
    L = ["# 19 run check (exploratory)", "",
         "Added after review, not pre-registered. Silent samples of Studies 14 and 18 pooled, as in `RESULTS.md`. "
         "Within (question, run), only samples from the same run are compared, so a detector gains nothing by "
         f"reading the run. 95% intervals from {NBOOT} bootstrap resamples of questions (for the (question, run) column, "
         f"each resampled question brings all of its groups, {C['n_questions_resampled']} questions); differences are paired.", "",
         "| silent samples | within question (as `RESULTS.md`) | within (question, run) |", "|---|---|---|",
         f"| groups with both outcomes | {C['n_mixed_question']} | {C['n_mixed_question_run']} |"]
    L += [f"| {A.LABELS[k]} | {f(a['auc'][k])} | {f(b['auc'][k])} |" for k in ("probe", "bow", "reader")]
    L += [f"| probe minus bag of words | {f(a['diff']['probe_minus_bow'])} | {f(b['diff']['probe_minus_bow'])} |",
          f"| probe minus frozen reader | {f(a['diff']['probe_minus_reader'])} | {f(b['diff']['probe_minus_reader'])} |",
          "", f"Run membership as a score, within question: {f(C['run_membership_within_question'])}."]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    for k in ("run14", "emb14", "run18", "emb18"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--out", default=A.HERE)
    ap.add_argument("--scores-out", help="optional .npz to keep the labels, groups and scores (keep it outside the repo)")
    a = ap.parse_args()
    rp = os.path.join(A.HERE, "RESULTS.json")
    P = A.pooled(a.run14, a.emb14, a.run18, a.emb18)
    C = check(P, json.load(open(rp)) if os.path.exists(rp) else None)
    if a.scores_out:  # only after check() has confirmed the scores reproduce RESULTS.json
        np.savez(a.scores_out, y=P["y"], groups=P["groups"], src=P["src"], sil=P["sil"], **{k: P["S"][k] for k in NAMES})
    write_text(os.path.join(a.out, "RUN-CHECK.json"), json.dumps(C, indent=1))
    write_text(os.path.join(a.out, "RUN-CHECK.md"), markdown(C))
    print(markdown(C))


if __name__ == "__main__":
    main()
