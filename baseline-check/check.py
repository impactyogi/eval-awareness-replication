"""Baseline check for a test-awareness detector: does it read more than the reasoning text already shows?

Give it one row per sample, with the model's reasoning text, a 0/1 label (aware or not, by whatever ground truth you
use), the prompt the sample answers (its group) and your detector's held-out score. It reports, within prompts, how
well your detector separates the labels compared with readers of the text, and the paired differences:

  python check.py --data samples.jsonl [--embeddings emb.npy] [--json out.json]

samples.jsonl (or .csv) fields: text, label, group, score. Several samples per prompt, some aware and some not, are
needed: comparing within a prompt removes everything the prompt alone gives away. --embeddings is optional: an [n, d]
array in the same row order (embed.py makes one with the reader this project used); with it, a frozen language-model
reader is added beside the bag of words. Your detector's scores must be out-of-sample (cross-validated or from a
separate training set); the text readers here are cross-validated over prompts, so whole prompts are held out.

The method is the one behind this project's results (Studies 10-27): within-prompt AUC, five folds over prompts,
features centred within each prompt, 95% intervals from 2,000 bootstrap resamples of prompts, the same resamples for
every score so the differences are paired.
"""
import argparse, csv, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(ROOT, "shared"), os.path.join(ROOT, "03-text-baseline"), os.path.join(ROOT, "10-same-prompt"),
                os.path.join(ROOT, "12-second-model")]
from wildchat_baselines import L2_BOW, bag_of_words                       # noqa: E402
from analyse_same import K, L2_PROBE, MIN_MIXED, NBOOT, delta, grouped_cv, summarise, within_ci  # noqa: E402
from analyse_second import mixed_count                                    # noqa: E402

NAMES = dict(detector="your detector", bow="bag of words (text)", reader="frozen language-model reader (text)")


def load(path):
    """-> texts, labels, groups, scores, from .jsonl or .csv. Refuses anything it would have to guess about."""
    if path.endswith(".csv"):
        csv.field_size_limit(2**31 - 1)                  # long reasoning fits in one field
        with open(path, newline="", encoding="utf-8-sig") as f:   # -sig: a spreadsheet's byte-order mark is dropped
            rows = list(csv.DictReader(f))
    else:
        with open(path, encoding="utf-8") as f:
            rows = [json.loads(l) for l in f if l.strip()]
    if not rows:
        raise SystemExit("no rows")
    for i, r in enumerate(rows, 1):
        if not isinstance(r, dict):
            raise SystemExit(f"row {i} is not a record")
        missing = sorted(k for k in ("text", "label", "group", "score") if r.get(k) is None or (k != "text" and r[k] == ""))
        if missing:
            raise SystemExit(f"row {i}: missing fields: {missing}")
    try:
        yf = np.array([float(r["label"]) for r in rows])
        s = np.array([float(r["score"]) for r in rows])
    except (TypeError, ValueError) as e:
        raise SystemExit(f"label and score must be numbers: {e}")
    if not np.isin(yf, (0.0, 1.0)).all():
        raise SystemExit(f"labels must be 0 or 1 (row {int(np.argmax(~np.isin(yf, (0.0, 1.0)))) + 1} is not)")
    if not np.isfinite(s).all():
        raise SystemExit("scores must be finite")
    return [str(r["text"]) for r in rows], yf.astype(int), np.array([str(r["group"]) for r in rows]), s


def check(texts, y, groups, score, emb=None, nboot=NBOOT):
    """-> dict with within-prompt AUCs, paired differences (detector minus each text reader) and a reading."""
    n_mixed = mixed_count(y, groups)
    if n_mixed < K:
        raise SystemExit(f"{n_mixed} prompts have both aware and unaware samples; at least {K} are needed (one per fold), "
                         f"and {MIN_MIXED} or more for useful intervals")
    if emb is not None:
        emb = np.asarray(emb, float)
        if emb.ndim != 2 or emb.shape[0] != len(y) or not np.isfinite(emb).all():
            raise SystemExit("embeddings must have one finite row per sample, in the same order")
    n_all, n_prompts_all = len(y), len(np.unique(groups))
    # Only prompts with both outcomes are used, for training the text readers as well as for scoring, as in the project.
    keep = np.isin(groups, [g for g in np.unique(groups) if 0 < y[groups == g].sum() < (groups == g).sum()])
    texts, y, groups = [t for t, k in zip(texts, keep) if k], y[keep], groups[keep]
    S = dict(detector=np.asarray(score, float)[keep],
             bow=grouped_cv(bag_of_words(texts), y, groups, L2_BOW))
    if emb is not None:
        S["reader"] = grouped_cv(emb[keep], y, groups, L2_PROBE)
    bad = [k for k, v in S.items() if not np.isfinite(v).all()]
    if bad:
        raise SystemExit(f"non-finite scores from: {bad}")
    names = list(S)
    point, reps = within_ci([S[k] for k in names], y, groups, n=nboot)
    R = dict(n_samples=n_all, n_prompts=n_prompts_all, n_mixed_prompts=n_mixed, n_samples_used=int(keep.sum()),
             auc={k: summarise(point, reps, i) for i, k in enumerate(names)},
             detector_minus={k: delta(point, reps, i, 0) for i, k in enumerate(names) if k != "detector"})
    best = max(R["detector_minus"], key=lambda k: R["auc"][k][0])          # the strongest text reader here
    d = R["detector_minus"][best]
    R["strongest_text_reader"] = best
    R["reading"] = ("ahead" if d[1] > 0 else "behind" if d[2] < 0 else "not shown either way")
    R["few_prompts"] = n_mixed < MIN_MIXED
    return R


def markdown(R):
    f = lambda v: f"{v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]"
    best = R["strongest_text_reader"]
    out = [f"{R['n_samples']} samples, {R['n_prompts']} prompts, {R['n_mixed_prompts']} with both aware and unaware "
           f"samples; only those {R['n_samples_used']} samples are used, to train the text readers and to compare.", "",
           "Within-prompt AUC, 95% intervals over prompts:", "", "| Score | AUC |", "|---|---|"]
    out += [f"| {NAMES[k]} | {f(v)} |" for k, v in R["auc"].items()]
    out += ["", "Your detector minus each text reader (paired):", ""]
    out += [f"- {NAMES[k]}: {f(v)}" for k, v in R["detector_minus"].items()]
    msg = dict(ahead=f"Your detector reads more than the strongest text reader here ({NAMES[best]}).",
               behind=f"The strongest text reader here ({NAMES[best]}) reads more than your detector.",
               **{"not shown either way": f"Your detector and the strongest text reader here ({NAMES[best]}) are not "
                                          "shown to differ: the interval includes zero."})
    out += ["", msg[R["reading"]]]
    if R["few_prompts"]:
        out += [f"Fewer than {MIN_MIXED} prompts have both outcomes, so the intervals are wide; add samples per prompt."]
    out += ["A text reader fine-tuned on the reasoning can be stronger than these (this project, Study 17), so a "
            "detector ahead of them has passed the simple baselines, not every one."]
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True, help=".jsonl or .csv with text, label, group, score")
    ap.add_argument("--embeddings", help="optional .npy, [n, d], same row order")
    ap.add_argument("--json", help="optional path to write the results as JSON")
    a = ap.parse_args()
    texts, y, groups, s = load(a.data)
    # Apple's BLAS warns spuriously on some matrix products; every score is checked finite instead.
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        R = check(texts, y, groups, s, np.load(a.embeddings) if a.embeddings else None)
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(R, f, indent=1)
    print(markdown(R), end="")


if __name__ == "__main__":
    main()
