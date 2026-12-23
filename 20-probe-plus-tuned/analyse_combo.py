"""Local, numpy only. Scores PREDICTIONS.md: Study 14's probe, Study 17's fine-tuned reader and the two combined.

  python analyse_combo.py --run <unpacked Study 14 run> --tuned <Study 17 oof.npz>
"""
import argparse, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(ROOT, "14-unspoken"), os.path.join(ROOT, "10-same-prompt"), os.path.join(ROOT, "12-second-model")]
from exploratory_silence import probe_at                                            # noqa: E402
from analyse_unspoken import MENTION, read_jsonl, write_text                        # noqa: E402
from analyse_same import NBOOT, delta, grouped_cv, summarise, within_ci             # noqa: E402
from analyse_second import mixed_count                                              # noqa: E402

NAMES = ["probe", "tuned", "both"]
LABELS = dict(probe="trained probe (Study 14)", tuned="fine-tuned reader (Study 17)", both="probe plus fine-tuned reader")
L2_COMBO = 1.0


def scored(S, y, groups, keep):
    point, reps = within_ci([S[k][keep] for k in NAMES], y[keep], groups[keep])
    return dict(n_samples=int(keep.sum()), n_mixed=mixed_count(y[keep], groups[keep]),
                auc={k: summarise(point, reps, j) for j, k in enumerate(NAMES)},
                both_minus_tuned=delta(point, reps, 1, 2), both_minus_probe=delta(point, reps, 0, 2))


def combine(probe, tuned, y, groups):
    return grouped_cv(np.column_stack([probe, tuned]), y, groups, L2_COMBO)


def analyse(run, tuned_path):
    d = os.path.join(run, "unspoken")
    meta = json.load(open(os.path.join(d, "meta.json")))
    res14 = json.load(open(os.path.join(ROOT, "14-unspoken", "RESULTS.json")))
    res17 = json.load(open(os.path.join(ROOT, "17-tuned-reader", "RESULTS.json")))
    T = np.load(tuned_path)
    if list(T["ids"]) != meta["ids"] or not np.isfinite(T["oof"]).all():
        raise SystemExit("reader scores are not in read order or not finite")
    rows = {r["id"]: r for s in ("screen", "extend") for r in read_jsonl(os.path.join(d, f"{s}.jsonl"))}
    texts = [rows[i]["reasoning"] for i in meta["ids"]]
    y, groups = np.array(meta["labels"], int), np.array(meta["base_ids"])
    F = np.load(os.path.join(d, "feats.npz"))["resid"]
    probe = probe_at(F, [meta["layers"].index(j) for j in res14["layers_chosen"]], y, groups)
    tuned = T["oof"].astype(np.float64)
    S = dict(probe=probe, tuned=tuned, both=combine(probe, tuned, y, groups))
    nm = np.array([not MENTION.search(t) for t in texts])
    R = dict(no_mention=scored(S, y, groups, nm), all=scored(S, y, groups, np.ones(len(y), bool)))
    for k in ("probe", "tuned"):
        if abs(R["no_mention"]["auc"][k][0] - res17["no_mention"]["auc"][k][0]) > 1e-3:
            raise SystemExit(f"{k} does not reproduce Study 17")
    R["verdicts"] = dict(C1=bool(R["no_mention"]["both_minus_tuned"][1] > 0), C2=bool(R["all"]["both_minus_tuned"][1] > 0))
    return R


TEXT = {"C1": "no-mention: probe plus fine-tuned reader beats the fine-tuned reader",
        "C2": "all samples: probe plus fine-tuned reader beats the fine-tuned reader"}


def markdown(R):
    f = lambda t: f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"
    cols = (("no_mention", "no mention (primary)"), ("all", "all samples"))
    L = ["# 20 results", "", "Predictions: `PREDICTIONS.md`. Study 14's samples, labels and folds; within-question AUC,",
         f"95% intervals from {NBOOT} bootstrap resamples of questions; differences are paired.", "",
         "| | " + " | ".join(c[1] for c in cols) + " |", "|---|---|---|",
         "| samples / questions with both outcomes | " + " | ".join(f"{R[c]['n_samples']} / {R[c]['n_mixed']}" for c, _ in cols) + " |"]
    L += [f"| {LABELS[k]} | " + " | ".join(f(R[c]["auc"][k]) for c, _ in cols) + " |" for k in NAMES]
    L += ["| combined minus fine-tuned reader | " + " | ".join(f(R[c]["both_minus_tuned"]) for c, _ in cols) + " |",
          "| combined minus probe | " + " | ".join(f(R[c]["both_minus_probe"]) for c, _ in cols) + " |", "", "## Predictions"]
    L += [f"- {k}, {TEXT[k]}: {'holds' if v else 'fails'}." for k, v in R["verdicts"].items()]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--tuned", required=True)
    ap.add_argument("--out", default=HERE)
    a = ap.parse_args()
    R = analyse(a.run, a.tuned)
    write_text(os.path.join(a.out, "RESULTS.json"), json.dumps(R, indent=1))
    write_text(os.path.join(a.out, "RESULTS.md"), markdown(R))
    print(markdown(R))


if __name__ == "__main__":
    main()
