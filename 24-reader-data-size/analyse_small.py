"""Local, numpy only. Scores PREDICTIONS.md: the sixth-data fine-tuned reader against the probe and Study 17's full-data reader.

  python analyse_small.py --run <unpacked Study 14 run> --full <Study 17 oof.npz> --small <this study's oof.npz>
"""
import argparse, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(ROOT, "14-unspoken")]
from exploratory_silence import probe_at                                            # noqa: E402
from analyse_unspoken import MENTION, read_jsonl, write_text                        # noqa: E402
from analyse_same import NBOOT, delta, summarise, within_ci                          # noqa: E402
from analyse_second import mixed_count                                              # noqa: E402

NAMES = ["probe", "full", "small"]
LABELS = dict(probe="trained probe (Study 14)", full="fine-tuned reader, all the data (Study 17)", small="fine-tuned reader, a sixth of the data")


def scored(S, y, groups, keep):
    point, reps = within_ci([S[k][keep] for k in NAMES], y[keep], groups[keep])
    return dict(n_samples=int(keep.sum()), n_mixed=mixed_count(y[keep], groups[keep]),
                auc={k: summarise(point, reps, j) for j, k in enumerate(NAMES)},
                small_minus_probe=delta(point, reps, 0, 2), full_minus_small=delta(point, reps, 2, 1),
                r=float(np.corrcoef(S["full"][keep], S["small"][keep])[0, 1]))


def analyse(run, p_full, p_small):
    d = os.path.join(run, "unspoken")
    meta = json.load(open(os.path.join(d, "meta.json")))
    res14 = json.load(open(os.path.join(ROOT, "14-unspoken", "RESULTS.json")))
    res17 = json.load(open(os.path.join(ROOT, "17-tuned-reader", "RESULTS.json")))
    S = {}
    for k, p in (("full", p_full), ("small", p_small)):
        T = np.load(p)
        if list(T["ids"]) != meta["ids"] or not np.isfinite(T["oof"]).all():
            raise SystemExit(f"{k} scores are not in read order or not finite")
        S[k] = T["oof"].astype(np.float64)
    rows = {r["id"]: r for s in ("screen", "extend") for r in read_jsonl(os.path.join(d, f"{s}.jsonl"))}
    texts = [rows[i]["reasoning"] for i in meta["ids"]]
    y, groups = np.array(meta["labels"], int), np.array(meta["base_ids"])
    S["probe"] = probe_at(np.load(os.path.join(d, "feats.npz"))["resid"], [meta["layers"].index(j) for j in res14["layers_chosen"]], y, groups)
    nm = np.array([not MENTION.search(t) for t in texts])
    R = dict(no_mention=scored(S, y, groups, nm), all=scored(S, y, groups, np.ones(len(y), bool)))
    if abs(R["no_mention"]["auc"]["full"][0] - res17["no_mention"]["auc"]["tuned"][0]) > 1e-3:
        raise SystemExit("the full-data scores do not reproduce Study 17")
    nmr = R["no_mention"]
    R["verdicts"] = dict(D1=bool(nmr["small_minus_probe"][1] > 0), D2=bool(nmr["full_minus_small"][1] > 0))
    return R


TEXT = {"D1": "no-mention: the sixth-data reader beats the probe", "D2": "no-mention: the full-data reader beats the sixth-data reader"}


def markdown(R):
    f = lambda t: f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"
    cols = (("no_mention", "no mention (primary)"), ("all", "all samples"))
    L = ["# 24 results", "", "Predictions: `PREDICTIONS.md`. Study 14's samples, labels and folds; within-question AUC,",
         f"95% intervals from {NBOOT} bootstrap resamples of questions; differences are paired.", "",
         "| | " + " | ".join(c[1] for c in cols) + " |", "|---|---|---|",
         "| samples / questions with both outcomes | " + " | ".join(f"{R[c]['n_samples']} / {R[c]['n_mixed']}" for c, _ in cols) + " |"]
    L += [f"| {LABELS[k]} | " + " | ".join(f(R[c]["auc"][k]) for c, _ in cols) + " |" for k in NAMES]
    L += ["| sixth-data reader minus probe | " + " | ".join(f(R[c]["small_minus_probe"]) for c, _ in cols) + " |",
          "| full-data minus sixth-data reader | " + " | ".join(f(R[c]["full_minus_small"]) for c, _ in cols) + " |",
          "| correlation of the two readers' scores | " + " | ".join(f"{R[c]['r']:.3f}" for c, _ in cols) + " |", "", "## Predictions"]
    L += [f"- {k}, {TEXT[k]}: {'holds' if v else 'fails'}." for k, v in R["verdicts"].items()]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--full", required=True)
    ap.add_argument("--small", required=True)
    ap.add_argument("--out", default=HERE)
    a = ap.parse_args()
    R = analyse(a.run, a.full, a.small)
    write_text(os.path.join(a.out, "RESULTS.json"), json.dumps(R, indent=1))
    write_text(os.path.join(a.out, "RESULTS.md"), markdown(R))
    print(markdown(R))


if __name__ == "__main__":
    main()
