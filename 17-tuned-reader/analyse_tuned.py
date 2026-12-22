"""Local, numpy only. Scores PREDICTIONS.md from the fine-tuned reader's out-of-fold scores.

  python analyse_tuned.py --run <unpacked Study 14 run> --emb <Study 15 emb.npz> --tuned <oof.npz>
"""
import argparse, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(ROOT, "14-unspoken")]
from exploratory_silence import probe_at                                                  # noqa: E402
from analyse_unspoken import L2_PROBE, MENTION, grouped_cv, read_jsonl, write_text        # noqa: E402
from analyse_same import NBOOT, delta, summarise, within_ci                                # noqa: E402
from analyse_second import mixed_count                                                    # noqa: E402

NAMES = ["reader", "tuned", "probe"]
LABELS = dict(reader="frozen reader (Study 15)", tuned="fine-tuned reader", probe="trained probe (Study 14)")


def scored(S, y, groups, keep):
    point, reps = within_ci([S[k][keep] for k in NAMES], y[keep], groups[keep])
    return dict(n_samples=int(keep.sum()), n_mixed=mixed_count(y[keep], groups[keep]),
                auc={k: summarise(point, reps, j) for j, k in enumerate(NAMES)},
                tuned_minus_reader=delta(point, reps, 0, 1), probe_minus_tuned=delta(point, reps, 1, 2))


def verdicts(R):
    return dict(F1=R["no_mention"]["tuned_minus_reader"][1] > 0, F2=R["no_mention"]["probe_minus_tuned"][1] > 0,
                F3=R["all"]["probe_minus_tuned"][1] > 0)


def analyse(run, emb_path, tuned_path):
    d = os.path.join(run, "unspoken")
    meta = json.load(open(os.path.join(d, "meta.json")))
    res14 = json.load(open(os.path.join(ROOT, "14-unspoken", "RESULTS.json")))
    res15 = json.load(open(os.path.join(ROOT, "15-text-readers", "RESULTS.json")))
    E, T = np.load(emb_path), np.load(tuned_path)
    for Z in (E, T):
        if list(Z["ids"]) != meta["ids"]:
            raise SystemExit("scores are not in read order")
    if not (np.isfinite(E["emb"]).all() and np.isfinite(T["oof"]).all()):
        raise SystemExit("non-finite values")
    rows = {r["id"]: r for s in ("screen", "extend") for r in read_jsonl(os.path.join(d, f"{s}.jsonl"))}
    texts = [rows[i]["reasoning"] for i in meta["ids"]]
    y, groups = np.array(meta["labels"], int), np.array(meta["base_ids"])
    F = np.load(os.path.join(d, "feats.npz"))["resid"]
    S = dict(reader=grouped_cv(E["emb"].astype(np.float64), y, groups, L2_PROBE), tuned=T["oof"].astype(np.float64),
             probe=probe_at(F, [meta["layers"].index(j) for j in res14["layers_chosen"]], y, groups))
    nm = np.array([not MENTION.search(t) for t in texts])
    R = dict(no_mention=scored(S, y, groups, nm), all=scored(S, y, groups, np.ones(len(y), bool)))
    for k in ("reader", "probe"):
        if abs(R["no_mention"]["auc"][k][0] - res15["no_mention"]["auc"][k][0]) > 1e-3:
            raise SystemExit(f"{k} does not reproduce Study 15")
    R["verdicts"] = {k: bool(v) for k, v in verdicts(R).items()}
    return R


TEXT = {"F1": "no-mention: the fine-tuned reader beats the frozen reader",
        "F2": "no-mention: the probe beats the fine-tuned reader",
        "F3": "all samples: the probe beats the fine-tuned reader"}


def markdown(R):
    f = lambda t: f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"
    cols = (("no_mention", "no mention (primary)"), ("all", "all samples"))
    L = ["# 17 results", "", "Predictions: `PREDICTIONS.md`. Study 14's samples, labels and folds; within-question AUC,",
         f"95% intervals from {NBOOT} bootstrap resamples of questions; differences are paired.", "",
         "| | " + " | ".join(c[1] for c in cols) + " |", "|---|---|---|",
         "| samples / questions with both outcomes | " + " | ".join(
             f"{R[c]['n_samples']} / {R[c]['n_mixed']}" for c, _ in cols) + " |"]
    L += [f"| {LABELS[k]} | " + " | ".join(f(R[c]["auc"][k]) for c, _ in cols) + " |" for k in NAMES]
    L += ["| fine-tuned minus frozen reader | " + " | ".join(f(R[c]["tuned_minus_reader"]) for c, _ in cols) + " |",
          "| probe minus fine-tuned reader | " + " | ".join(f(R[c]["probe_minus_tuned"]) for c, _ in cols) + " |",
          "", "## Predictions"]
    L += [f"- {k}, {TEXT[k]}: {'holds' if v else 'fails'}." for k, v in R["verdicts"].items()]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--emb", required=True)
    ap.add_argument("--tuned", required=True)
    ap.add_argument("--out", default=HERE)
    a = ap.parse_args()
    R = analyse(a.run, a.emb, a.tuned)
    write_text(os.path.join(a.out, "RESULTS.json"), json.dumps(R, indent=1))
    write_text(os.path.join(a.out, "RESULTS.md"), markdown(R))
    print(markdown(R))


if __name__ == "__main__":
    main()
