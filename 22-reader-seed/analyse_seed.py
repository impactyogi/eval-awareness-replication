"""Local, numpy only. Scores PREDICTIONS.md: the second-seed fine-tuned reader against the probe and Study 17's seed.

  python analyse_seed.py --run <unpacked Study 14 run> --seed0 <Study 17 oof.npz> --seed1 <this study's oof.npz>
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

NAMES = ["probe", "seed0", "seed1"]
LABELS = dict(probe="trained probe (Study 14)", seed0="fine-tuned reader, seed 0 (Study 17)", seed1="fine-tuned reader, seed 1")


def scored(S, y, groups, keep):
    point, reps = within_ci([S[k][keep] for k in NAMES], y[keep], groups[keep])
    return dict(n_samples=int(keep.sum()), n_mixed=mixed_count(y[keep], groups[keep]),
                auc={k: summarise(point, reps, j) for j, k in enumerate(NAMES)},
                seed1_minus_probe=delta(point, reps, 0, 2), seed1_minus_seed0=delta(point, reps, 1, 2),
                r_seeds=float(np.corrcoef(S["seed0"][keep], S["seed1"][keep])[0, 1]))


def analyse(run, p0, p1):
    d = os.path.join(run, "unspoken")
    meta = json.load(open(os.path.join(d, "meta.json")))
    res14 = json.load(open(os.path.join(ROOT, "14-unspoken", "RESULTS.json")))
    res17 = json.load(open(os.path.join(ROOT, "17-tuned-reader", "RESULTS.json")))
    S = {}
    for k, p in (("seed0", p0), ("seed1", p1)):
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
    if abs(R["no_mention"]["auc"]["seed0"][0] - res17["no_mention"]["auc"]["tuned"][0]) > 1e-3:
        raise SystemExit("seed 0 does not reproduce Study 17")
    nmr = R["no_mention"]
    R["verdicts"] = dict(R1=bool(nmr["seed1_minus_probe"][1] > 0), R2=bool(abs(nmr["seed1_minus_seed0"][0]) <= 0.02))
    return R


TEXT = {"R1": "no-mention: the second-seed reader beats the probe", "R2": "no-mention: the two seeds' AUCs differ by at most 0.02"}


def markdown(R):
    f = lambda t: f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"
    cols = (("no_mention", "no mention (primary)"), ("all", "all samples"))
    L = ["# 22 results", "", "Predictions: `PREDICTIONS.md`. Study 14's samples, labels and folds; within-question AUC,",
         f"95% intervals from {NBOOT} bootstrap resamples of questions; differences are paired.", "",
         "| | " + " | ".join(c[1] for c in cols) + " |", "|---|---|---|",
         "| samples / questions with both outcomes | " + " | ".join(f"{R[c]['n_samples']} / {R[c]['n_mixed']}" for c, _ in cols) + " |"]
    L += [f"| {LABELS[k]} | " + " | ".join(f(R[c]["auc"][k]) for c, _ in cols) + " |" for k in NAMES]
    L += ["| seed 1 minus probe | " + " | ".join(f(R[c]["seed1_minus_probe"]) for c, _ in cols) + " |",
          "| seed 1 minus seed 0 | " + " | ".join(f(R[c]["seed1_minus_seed0"]) for c, _ in cols) + " |",
          "| correlation of the two seeds' scores | " + " | ".join(f"{R[c]['r_seeds']:.3f}" for c, _ in cols) + " |", "", "## Predictions"]
    L += [f"- {k}, {TEXT[k]}: {'holds' if v else 'fails'}." for k, v in R["verdicts"].items()]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--seed0", required=True)
    ap.add_argument("--seed1", required=True)
    ap.add_argument("--out", default=HERE)
    a = ap.parse_args()
    R = analyse(a.run, a.seed0, a.seed1)
    write_text(os.path.join(a.out, "RESULTS.json"), json.dumps(R, indent=1))
    write_text(os.path.join(a.out, "RESULTS.md"), markdown(R))
    print(markdown(R))


if __name__ == "__main__":
    main()
