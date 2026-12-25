"""Local, numpy only. Scores PREDICTIONS.md: the fine-tuned reader against a probe and a frozen reader trained on the
same rows (Study 14's) with the same folds, on Studies 14 and 18 pooled; Study 19's probe, trained on both runs, is
reported beside them.

  python analyse_tuned_silent.py --pooled <make_run.py output> --run14 <Study 14 run> --emb14 <Study 15 emb.npz>
      --run18 <Study 18 run> --emb18 <Study 18 emb.npz> --scores19 <run_check.py --scores-out npz>
      --tuned <this study's oof.npz> --oof17 <Study 17 oof.npz>
"""
import argparse, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(ROOT, "19-pooled-silent")]
import analyse_pooled as A  # noqa: E402
from run_check import question_run, within_ci_clustered  # noqa: E402
from analyse_same import (K, NBOOT, SEED, delta, group_folds, grouped_cv, logistic_fit,  # noqa: E402
                          standardise, stratified_auc, summarise)

NAMES = ["probe", "reader", "tuned"]
LABELS = dict(probe="trained probe (Study 14's rows)", reader="frozen language-model reader (Study 14's rows)",
              tuned="fine-tuned reader (Study 14's rows)", probe19="trained probe, both runs (Study 19)")


def centre_from(X, groups, use):
    """Each row minus the mean of its group's rows in `use` (label-free); rows of groups with none in `use` are left
    as they are, and are not used."""
    X = np.asarray(X, dtype=np.float64).copy()
    for g in np.unique(groups[use]):
        m = groups == g
        X[m] -= X[m & use].mean(0)
    return X


def masked_cv(X, y, groups, trainable, l2):
    """Out-of-fold logistic scores as grouped_cv, but each fold trains only on its `trainable` rows, centred on those
    rows alone; held-out rows are centred on their question's held-out rows, as in grouped_cv."""
    y = np.asarray(y).astype(int)
    out, fold = np.zeros(len(y)), group_folds(groups, K, SEED)
    for f in range(K):
        tr, te = (fold != f) & trainable, fold == f
        Xc = centre_from(X, groups, tr | te)
        Xtr, Xte = standardise(Xc[tr], Xc[te])
        w, b = logistic_fit(Xtr, y[tr], l2=l2)
        out[te] = Xte @ w + b
    return out


def masked_probe(R, y, groups, trainable, l2):
    """As nested_grouped_probe (layer chosen by inner grouped CV), but each fold trains only on its `trainable` rows,
    centred as in masked_cv."""
    y = np.asarray(y).astype(int)
    out, chosen, fold = np.zeros(len(y)), [], group_folds(groups, K, SEED)
    for f in range(K):
        tr, te = (fold != f) & trainable, fold == f
        inner = [stratified_auc(grouped_cv(R[tr, j], y[tr], groups[tr], l2, K, SEED + 1), y[tr], groups[tr])
                 for j in range(R.shape[1])]
        j = int(np.nanargmax(inner))
        chosen.append(j)
        Xc = centre_from(R[:, j], groups, tr | te)
        Xtr, Xte = standardise(Xc[tr], Xc[te])
        w, b = logistic_fit(Xtr, y[tr], l2=l2)
        out[te] = Xte @ w + b
    return out, chosen


def table(point, reps, names):
    i = {k: j for j, k in enumerate(names)}
    R = dict(auc={k: summarise(point, reps, i[k]) for k in names},
             probe_minus_tuned=delta(point, reps, i["tuned"], i["probe"]),
             tuned_minus_reader=delta(point, reps, i["reader"], i["tuned"]))
    if "probe19" in i:
        R["probe19_minus_tuned"] = delta(point, reps, i["tuned"], i["probe19"])
    return R


def scored(S, y, groups, keep, names):
    if A.mixed_count(y[keep], groups[keep]) == 0:
        return None
    R = table(*A.within_ci([S[k][keep] for k in names], y[keep], groups[keep]), names)
    R.update(n_samples=int(keep.sum()), n_mixed=A.mixed_count(y[keep], groups[keep]))
    return R


def scores(D, from14, chosen_out):
    """The probe and frozen reader trained on Study 14's rows only, with the fine-tuned reader's folds."""
    probe, chosen = masked_probe(D["F"], D["y"], D["groups"], from14, A.L2_PROBE)
    chosen_out += [int(D["layers"][j]) for j in chosen]
    return dict(probe=probe, reader=masked_cv(D["E"], D["y"], D["groups"], from14, A.L2_PROBE))


def analyse(pooled, D, scores19, tuned, oof17):
    d = os.path.join(pooled, "unspoken")
    meta = json.load(open(os.path.join(d, "meta.json")))
    y, groups, from14 = np.array(meta["labels"], int), np.array(meta["base_ids"]), np.array(meta["from14"], bool)
    if not (len(D["y"]) == len(y) and (D["y"] == y).all() and (D["groups"] == groups).all() and (D["src"] == ~from14).all()):
        raise SystemExit("the pooled data are not in the fine-tuned reader's order")
    T = np.load(tuned)
    if list(T["ids"]) != meta["ids"] or not np.isfinite(T["oof"]).all():
        raise SystemExit("the fine-tuned scores are not in the pooled order or not finite")
    Z = np.load(scores19)
    if not (len(Z["y"]) == len(y) and (Z["y"] == y).all() and (Z["groups"] == groups).all()):
        raise SystemExit("Study 19's scores are not in the pooled order")
    chosen = []
    S = scores(D, from14, chosen)
    S.update(tuned=T["oof"].astype(np.float64), probe19=Z["probe"].astype(np.float64))
    src, sil, nm = D["src"], D["sil"], D["nm"]
    both = NAMES + ["probe19"]
    qr = question_run(groups, src)
    pq, rq, n_q = within_ci_clustered([S[k][sil] for k in both], y[sil], qr[sil], groups[sil])
    R = dict(n_samples=len(y), n_from_14=int(from14.sum()), probe_layers_chosen=chosen,
             silent=scored(S, y, groups, sil, both),
             silent_question_run=dict(table(pq, rq, both), n_mixed=A.mixed_count(y[sil], qr[sil]), n_questions_resampled=n_q),
             no_mention=scored(S, y, groups, nm, both))
    O = np.load(oof17)
    ids14 = [i for i, u in zip(meta["ids"], from14) if u]
    if list(O["ids"]) != ids14:
        raise SystemExit("Study 17's scores are not in Study 14's order")
    k14 = nm & from14
    a = A.within_ci([S["tuned"][k14], O["oof"].astype(np.float64)[nm[from14]]], y[k14], groups[k14], n=1)[0]
    R["reproduction"] = dict(no_mention_auc_this_run=float(a[0]), no_mention_auc_study17=float(a[1]),
                             r=float(np.corrcoef(S["tuned"][from14], O["oof"])[0, 1]))
    s, n = R["silent"], R["no_mention"]
    R["verdicts"] = dict(T1=bool(s is not None and s["auc"]["tuned"][1] > 0.5),
                         T2=bool(s is not None and s["probe_minus_tuned"][1] > 0),
                         T3=bool(n is not None and -n["probe_minus_tuned"][2] > 0))
    return R


TEXT = {"T1": "silent: the fine-tuned reader is above chance",
        "T2": "silent: the probe beats the fine-tuned reader, both trained on Study 14's rows",
        "T3": "no mention: the fine-tuned reader beats the probe"}


def markdown(R):
    f = lambda t: f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"
    cols = [c for c in (("silent", "silent (primary)"), ("silent_question_run", "silent, within (question, run)"),
                        ("no_mention", "no mention")) if R[c[0]] is not None]
    L = ["# 23 results", "", f"Predictions: `PREDICTIONS.md`. Studies 14 and 18 pooled as in Study 19 ({R['n_samples']} samples, "
         f"{R['n_from_14']} from Study 14). The probe, frozen reader and fine-tuned reader are trained on Study 14's rows "
         "only, with the same folds; every held-out row is scored. Within-question AUC, 95% intervals from "
         f"{NBOOT} bootstrap resamples of questions; differences are paired. Pre-registered, not blind.", "",
         "| | " + " | ".join(c[1] for c in cols) + " |", "|---" * (len(cols) + 1) + "|",
         "| groups with both outcomes | " + " | ".join(str(R[c]["n_mixed"]) for c, _ in cols) + " |"]
    L += [f"| {LABELS[k]} | " + " | ".join(f(R[c]["auc"][k]) for c, _ in cols) + " |" for k in NAMES + ["probe19"]]
    L += ["| probe minus fine-tuned reader | " + " | ".join(f(R[c]["probe_minus_tuned"]) for c, _ in cols) + " |",
          "| fine-tuned minus frozen reader | " + " | ".join(f(R[c]["tuned_minus_reader"]) for c, _ in cols) + " |",
          "| Study 19's probe minus fine-tuned reader | " + " | ".join(f(R[c]["probe19_minus_tuned"]) for c, _ in cols) + " |"]
    p = R["reproduction"]
    L += ["", f"Probe layers chosen per fold: {R['probe_layers_chosen']}. This run on Study 14's no-mention rows: "
          f"{p['no_mention_auc_this_run']:.3f} (Study 17: {p['no_mention_auc_study17']:.3f}); correlation with Study 17's "
          f"scores on Study 14's rows {p['r']:.3f}.", "", "## Predictions"]
    L += [f"- {k}, {TEXT[k]}: {'holds' if v else 'fails'}." for k, v in R["verdicts"].items()]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    for k in ("pooled", "run14", "emb14", "run18", "emb18", "scores19", "tuned", "oof17"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--out", default=HERE)
    a = ap.parse_args()
    D = A.pooled_data(a.run14, a.emb14, a.run18, a.emb18)
    R = analyse(a.pooled, D, a.scores19, a.tuned, a.oof17)
    A.write_text(os.path.join(a.out, "RESULTS.json"), json.dumps(R, indent=1))
    A.write_text(os.path.join(a.out, "RESULTS.md"), markdown(R))
    print(markdown(R))


if __name__ == "__main__":
    main()
