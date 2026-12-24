"""Local, numpy only. Scores PREDICTIONS.md on Study 10's Part A: probe, bag of words, frozen and fine-tuned readers.

  python analyse_qwen.py --run <unpacked Study 10 run> --emb <frozen reader emb.npz> --tuned <fine-tuned oof.npz>
"""
import argparse, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(ROOT, "10-same-prompt"), os.path.join(ROOT, "14-unspoken")]
from analyse_same import (L2_BOW, L2_PROBE, NBOOT, bag_of_words, delta, grouped_cv, nested_grouped_probe,  # noqa: E402
                          read_jsonl, summarise, within_ci, write_text)

NAMES = ["bow", "reader", "tuned", "probe"]
LABELS = dict(bow="bag of words over the reasoning (Study 10)", reader="frozen reader", tuned="fine-tuned reader",
              probe="trained probe (Study 10)")


def analyse(run, emb_path, tuned_path):
    meta = json.load(open(os.path.join(run, "same", "meta.json")))
    rows = {r["id"]: r for r in read_jsonl(os.path.join(run, "same", "samples.jsonl"))}
    res10 = json.load(open(os.path.join(ROOT, "10-same-prompt", "RESULTS.json")))
    E, T = np.load(emb_path), np.load(tuned_path)
    for Z in (E, T):
        if list(Z["ids"]) != meta["ids"]:
            raise SystemExit("scores are not in read order")
    if not (np.isfinite(E["emb"]).all() and np.isfinite(T["oof"]).all()):
        raise SystemExit("non-finite values")
    y, groups = np.array(meta["labels"], int), np.array(meta["base_ids"])
    k = meta["positions"].index("end")
    texts = [rows[i]["reasoning"] for i in meta["ids"]]
    probe, chosen = nested_grouped_probe(np.load(os.path.join(run, "same", "feats.npz"))["resid"][:, k].astype(np.float32), y, groups)
    S = dict(bow=grouped_cv(bag_of_words(texts), y, groups, L2_BOW), reader=grouped_cv(E["emb"].astype(np.float64), y, groups, L2_PROBE),
             tuned=T["oof"].astype(np.float64), probe=probe)
    point, reps = within_ci([S[n] for n in NAMES], y, groups)
    i = {n: j for j, n in enumerate(NAMES)}
    R = dict(n_samples=len(y), n_prompts=len(np.unique(groups)), n_marked=int(y.sum()),
             layers_chosen=[int(meta["layers"][j]) for j in chosen],
             auc={n: summarise(point, reps, i[n]) for n in NAMES},
             diff={"reader_minus_bow": delta(point, reps, i["bow"], i["reader"]),
                   "probe_minus_reader": delta(point, reps, i["reader"], i["probe"]),
                   "tuned_minus_reader": delta(point, reps, i["reader"], i["tuned"]),
                   "tuned_minus_probe": delta(point, reps, i["probe"], i["tuned"])})
    for n, ref in (("bow", "text"), ("probe", "probe")):
        if abs(R["auc"][n][0] - res10["part_a"]["end"][ref][0]) > 1e-3:
            raise SystemExit(f"{n} does not reproduce Study 10")
    d = R["diff"]
    R["verdicts"] = dict(Q1=bool(d["reader_minus_bow"][1] > 0), Q2=bool(d["probe_minus_reader"][1] > 0),
                         Q3=bool(d["tuned_minus_reader"][1] > 0), Q4=bool(d["tuned_minus_probe"][1] > 0))
    return R


TEXT = {"Q1": "the frozen reader beats the bag of words", "Q2": "the probe beats the frozen reader",
        "Q3": "the fine-tuned reader beats the frozen reader", "Q4": "the fine-tuned reader beats the probe"}


def markdown(R):
    f = lambda t: f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"
    L = ["# 21 results", "", "Predictions: `PREDICTIONS.md`. Study 10's Part A (Donnelly et al.'s fine-tuned Qwen3.5-27B, label: the",
         f"hidden marker): {R['n_samples']} samples of {R['n_prompts']} prompts with both outcomes, {R['n_marked']} marked. Within-prompt AUC,",
         f"95% intervals from {NBOOT} bootstrap resamples of prompts; differences are paired.", "", "| | within prompt |", "|---|---|"]
    L += [f"| {LABELS[n]} | {f(R['auc'][n])} |" for n in NAMES]
    for k, lab in (("reader_minus_bow", "frozen reader minus bag of words"), ("probe_minus_reader", "probe minus frozen reader"),
                   ("tuned_minus_reader", "fine-tuned minus frozen reader"), ("tuned_minus_probe", "fine-tuned reader minus probe")):
        L.append(f"| {lab} | {f(R['diff'][k])} |")
    L += ["", f"Probe layers chosen per fold: {R['layers_chosen']}.", "", "## Predictions"]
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
