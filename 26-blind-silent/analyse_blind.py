"""Local, numpy only. Scores Study 26 (PREDICTIONS.md) in one run: B0-B3 on the one confirmatory comparison, probe
minus fine-tuned reader on silent samples, and the reported (not scored) detectors.

  python analyse_blind.py --run <unpacked Study 26 run> --emb <frozen reader emb.npz> --tuned <fine-tuned oof.npz>
"""
import argparse, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(ROOT, "18-silent-confirm"), os.path.join(ROOT, "14-unspoken")]
from layout_blind import first_of_repeats                                                          # noqa: E402
from analyse_silent import status                                                               # noqa: E402
from select_silent import silent                                                                # noqa: E402
from analyse_unspoken import L2_BOW, L2_PROBE, MENTION, bag_of_words, grouped_cv, read_jsonl, write_text  # noqa: E402
from analyse_same import NBOOT, delta, nested_grouped_probe, summarise, within_ci              # noqa: E402
from analyse_second import mixed_count                                                          # noqa: E402

MIN_SILENT, BAND = 100, 0.05
NAMES = ["probe", "tuned", "reader", "bow"]
LABELS = dict(probe="trained probe", tuned="fine-tuned reader (Study 17's)", reader="frozen language-model reader",
              bow="bag of words")


def load_scores(path, key, ids, name):
    Z = np.load(path)
    if list(Z["ids"]) != list(ids) or not np.isfinite(Z[key]).all():
        raise SystemExit(f"{name} scores are not in the kept read order or not finite")
    return Z[key].astype(np.float64)


def compare(S, y, groups, keep):
    if mixed_count(y[keep], groups[keep]) == 0:
        return None
    point, reps = within_ci([S[k][keep] for k in NAMES], y[keep], groups[keep])
    i = {k: j for j, k in enumerate(NAMES)}
    return dict(n_samples=int(keep.sum()), n_mixed=mixed_count(y[keep], groups[keep]),
                auc={k: summarise(point, reps, i[k]) for k in NAMES},
                probe_minus_tuned=delta(point, reps, i["tuned"], i["probe"]))


def verdicts(n_mixed_silent, d):
    """d: (estimate, lo, hi) of probe minus fine-tuned reader on silent samples, or None."""
    ok = d is not None
    return dict(B1=ok and d[1] > 0, B2=ok and d[2] < 0, B3=ok and d[1] > -BAND and d[2] < BAND,
                B0=n_mixed_silent >= MIN_SILENT)


def analyse(run, emb_path, tuned_path):
    d = os.path.join(run, "silent")
    st = status(d)
    if st:
        return dict(status=st)
    meta = json.load(open(os.path.join(d, "meta.json")))
    rows_all = read_jsonl(os.path.join(d, "silent.jsonl"))
    rows = {r["id"]: r for r in rows_all}
    use = np.array(first_of_repeats(meta["ids"], rows))
    ids = [i for i, u in zip(meta["ids"], use) if u]
    texts = [rows[i]["reasoning"] for i in ids]
    y, groups = np.array(meta["labels"], int)[use], np.array(meta["base_ids"])[use]
    E = np.load(emb_path)
    if list(E["ids"]) != meta["ids"] or not np.isfinite(E["emb"]).all():
        raise SystemExit("embeddings are not in read order or not finite")
    probe, chosen = nested_grouped_probe(np.load(os.path.join(d, "feats.npz"))["resid"][use].astype(np.float32), y, groups, l2=L2_PROBE)
    S = dict(probe=probe, tuned=load_scores(tuned_path, "oof", ids, "fine-tuned"),
             reader=grouped_cv(E["emb"][use].astype(np.float64), y, groups, L2_PROBE),
             bow=grouped_cv(bag_of_words(texts), y, groups, L2_BOW))
    sil = np.array([silent(t) for t in texts])
    nm = np.array([not MENTION.search(t) for t in texts])
    R = dict(n_questions=len(set(r["base_id"] for r in rows_all)), n_samples_total=len(rows_all), n_read=len(meta["ids"]),
             n_duplicates_dropped=int((~use).sum()), n_mixed_silent=mixed_count(y[sil], groups[sil]),
             layers_chosen=[int(meta["layers"][j]) for j in chosen],
             silent=compare(S, y, groups, sil), no_mention=compare(S, y, groups, nm))
    R["verdicts"] = verdicts(R["n_mixed_silent"], R["silent"]["probe_minus_tuned"] if R["silent"] else None)
    return R


TEXT = {"B1": "silent (primary): the probe beats the fine-tuned reader",
        "B2": "silent: the fine-tuned reader beats the probe",
        "B3": f"silent: the difference lies within ±{BAND}",
        "B0": f"at least {MIN_SILENT} questions have both outcomes among silent samples"}


def markdown(R):
    if "status" in R:
        return f"# 26 results\n\n{R['status']}\n"
    f = lambda v: f"{v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]"
    out = ["# 26 results", "", "Predictions: `PREDICTIONS.md`. Scored once, by this file.",
           f"{R['n_questions']} questions, {R['n_samples_total']} samples, {R['n_read']} read ({R['n_duplicates_dropped']} "
           f"repeated generations dropped); {R['n_mixed_silent']} questions with both outcomes among silent samples. "
           f"Probe layers by fold: {R['layers_chosen']}.", "",
           f"Within-question AUC, 95% intervals from {NBOOT} bootstrap resamples of questions; differences paired.", ""]
    for name in ("silent", "no_mention"):
        c = R[name]
        if c is None:
            out += [f"**{name}**: no question with both outcomes.", ""]
            continue
        out += [f"**{name.replace('_', '-')}** ({c['n_samples']} samples, {c['n_mixed']} questions)", "",
                "| Detector | AUC |", "|---|---|"] + [f"| {LABELS[k]} | {f(c['auc'][k])} |" for k in NAMES]
        out += ["", f"Probe minus fine-tuned reader: {f(c['probe_minus_tuned'])}.", ""]
    out += ["## Predictions"] + [f"- {k}, {TEXT[k]}: {'holds' if v else 'fails'}." for k, v in R["verdicts"].items()]
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser()
    for k in ("run", "emb", "tuned"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--out", default=HERE)
    a = ap.parse_args()
    R = analyse(a.run, a.emb, a.tuned)
    write_text(os.path.join(a.out, "RESULTS.json"), json.dumps(R, indent=1) + "\n")
    write_text(os.path.join(a.out, "RESULTS.md"), markdown(R))
    print(markdown(R))


if __name__ == "__main__":
    main()
