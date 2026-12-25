"""Local, numpy. Exploratory, added after review: Study 19's silent comparison scored within each (question, run).

The two runs (Studies 14 and 18) were sampled separately. Scoring within question alone lets a detector gain by
reading which run a sample came from, when the type-hint rate differs between runs. Scoring within each
(question, run) group pairs only samples from the same run, so reading the run gains nothing.

  python run_check.py --run14 <unpacked Study 14 run> --emb14 emb15.npz --run18 <unpacked Study 18 run> --emb18 emb18.npz
"""
import argparse, json, os

import numpy as np

import analyse_pooled as A
from analyse_pooled import compare, mixed_count, within_ci, write_text
from analyse_same import NBOOT, summarise


def question_run(groups, src):
    """One group per (question, run)."""
    return np.array([f"{g}|{s}" for g, s in zip(groups, src)])


def check(P, results):
    y, groups, src, S, sil = (P[k] for k in ("y", "groups", "src", "S", "sil"))
    by_q = compare(S, y, groups, sil)
    if results is not None and abs(by_q["auc"]["probe"][0] - results["silent"]["auc"]["probe"][0]) > 1e-9:
        raise SystemExit("the scores do not reproduce RESULTS.json")
    qr = question_run(groups, src)
    point, reps = within_ci([src[sil].astype(float)], y[sil], groups[sil])
    return dict(n_silent=int(sil.sum()), n_mixed_question=mixed_count(y[sil], groups[sil]),
                n_mixed_question_run=mixed_count(y[sil], qr[sil]),
                run_membership_within_question=summarise(point, reps, 0),
                within_question=by_q, within_question_run=compare(S, y, qr, sil))


def markdown(C):
    f = lambda t: f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"
    a, b = C["within_question"], C["within_question_run"]
    L = ["# 19 run check (exploratory)", "",
         "Added after review, not pre-registered. Silent samples of Studies 14 and 18 pooled, as in `RESULTS.md`. "
         "Within (question, run), only samples from the same run are compared, so a detector gains nothing by "
         f"reading the run. 95% intervals from {NBOOT} bootstrap resamples of the groups; differences are paired.", "",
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
    a = ap.parse_args()
    rp = os.path.join(A.HERE, "RESULTS.json")
    C = check(A.pooled(a.run14, a.emb14, a.run18, a.emb18), json.load(open(rp)) if os.path.exists(rp) else None)
    write_text(os.path.join(a.out, "RUN-CHECK.json"), json.dumps(C, indent=1))
    write_text(os.path.join(a.out, "RUN-CHECK.md"), markdown(C))
    print(markdown(C))


if __name__ == "__main__":
    main()
