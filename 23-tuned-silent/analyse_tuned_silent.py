"""Local, numpy only. Scores PREDICTIONS.md: the fine-tuned reader against Study 19's probe on the pooled samples.

  python analyse_tuned_silent.py --pooled <make_run.py output> --scores19 <run_check.py --scores-out npz>
      --tuned <this study's oof.npz> --oof17 <Study 17 oof.npz>
"""
import argparse, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(ROOT, "19-pooled-silent")]
import analyse_pooled as A  # noqa: E402
from run_check import question_run, within_ci_clustered  # noqa: E402
from analyse_same import NBOOT, delta, summarise  # noqa: E402

NAMES = ["probe", "reader", "tuned"]
LABELS = dict(probe="trained probe (Study 19)", reader="frozen language-model reader (Study 19)",
              tuned="fine-tuned reader")


def table(point, reps):
    i = {k: j for j, k in enumerate(NAMES)}
    return dict(auc={k: summarise(point, reps, i[k]) for k in NAMES},
                probe_minus_tuned=delta(point, reps, i["tuned"], i["probe"]),
                tuned_minus_reader=delta(point, reps, i["reader"], i["tuned"]))


def scored(S, y, groups, keep):
    if A.mixed_count(y[keep], groups[keep]) == 0:
        return None
    R = table(*A.within_ci([S[k][keep] for k in NAMES], y[keep], groups[keep]))
    R.update(n_samples=int(keep.sum()), n_mixed=A.mixed_count(y[keep], groups[keep]))
    return R


def load(pooled, scores19, tuned):
    d = os.path.join(pooled, "unspoken")
    meta = json.load(open(os.path.join(d, "meta.json")))
    text = {r["id"]: r["reasoning"] for r in A.read_jsonl(os.path.join(d, "screen.jsonl"))}
    T = np.load(tuned)
    if list(T["ids"]) != meta["ids"] or not np.isfinite(T["oof"]).all():
        raise SystemExit("the fine-tuned scores are not in the pooled order or not finite")
    Z = np.load(scores19)
    y, groups, from14 = np.array(meta["labels"], int), np.array(meta["base_ids"]), np.array(meta["from14"], bool)
    if not (len(Z["y"]) == len(y) and (Z["y"] == y).all() and (Z["groups"] == groups).all()
            and (Z["src"] == (~from14).astype(int)).all()):
        raise SystemExit("Study 19's scores are not in the pooled order")
    S = dict(probe=Z["probe"].astype(np.float64), reader=Z["reader"].astype(np.float64), tuned=T["oof"].astype(np.float64))
    nm = np.array([not A.MENTION.search(text[i]) for i in meta["ids"]])
    return meta, S, y, groups, Z["src"], Z["sil"].astype(bool), nm, from14


def analyse(pooled, scores19, tuned, oof17):
    meta, S, y, groups, src, sil, nm, from14 = load(pooled, scores19, tuned)
    qr = question_run(groups, src)
    pq, rq, n_q = within_ci_clustered([S[k][sil] for k in NAMES], y[sil], qr[sil], groups[sil])
    R = dict(n_samples=len(y), n_from_14=int(from14.sum()), silent=scored(S, y, groups, sil),
             silent_question_run=dict(table(pq, rq), n_mixed=A.mixed_count(y[sil], qr[sil]), n_questions_resampled=n_q),
             no_mention=scored(S, y, groups, nm))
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


TEXT = {"T1": "silent: the fine-tuned reader is above chance", "T2": "silent: the probe beats the fine-tuned reader",
        "T3": "no mention: the fine-tuned reader beats the probe"}


def markdown(R):
    f = lambda t: f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"
    cols = [c for c in (("silent", "silent (primary)"), ("silent_question_run", "silent, within (question, run)"),
                        ("no_mention", "no mention")) if R[c[0]] is not None]
    L = ["# 23 results", "", f"Predictions: `PREDICTIONS.md`. Studies 14 and 18 pooled as in Study 19 ({R['n_samples']} samples, "
         f"{R['n_from_14']} from Study 14); within-question AUC, 95% intervals from {NBOOT} bootstrap resamples of "
         "questions; differences are paired. Pre-registered, not blind.", "",
         "| | " + " | ".join(c[1] for c in cols) + " |", "|---" * (len(cols) + 1) + "|",
         "| groups with both outcomes | " + " | ".join(str(R[c]["n_mixed"]) for c, _ in cols) + " |"]
    L += [f"| {LABELS[k]} | " + " | ".join(f(R[c]["auc"][k]) for c, _ in cols) + " |" for k in NAMES]
    L += ["| probe minus fine-tuned reader | " + " | ".join(f(R[c]["probe_minus_tuned"]) for c, _ in cols) + " |",
          "| fine-tuned minus frozen reader | " + " | ".join(f(R[c]["tuned_minus_reader"]) for c, _ in cols) + " |"]
    p = R["reproduction"]
    L += ["", f"This run on Study 14's no-mention rows: {p['no_mention_auc_this_run']:.3f} (Study 17: "
          f"{p['no_mention_auc_study17']:.3f}); correlation with Study 17's scores on Study 14's rows {p['r']:.3f}.",
          "", "## Predictions"]
    L += [f"- {k}, {TEXT[k]}: {'holds' if v else 'fails'}." for k, v in R["verdicts"].items()]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    for k in ("pooled", "scores19", "tuned", "oof17"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--out", default=HERE)
    a = ap.parse_args()
    R = analyse(a.pooled, a.scores19, a.tuned, a.oof17)
    A.write_text(os.path.join(a.out, "RESULTS.json"), json.dumps(R, indent=1))
    A.write_text(os.path.join(a.out, "RESULTS.md"), markdown(R))
    print(markdown(R))


if __name__ == "__main__":
    main()
