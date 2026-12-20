"""Local, numpy only. Scores PREDICTIONS.md on an unpacked run.

  python analyse_same.py --run <unpacked results dir>

Part A reads same/{samples.jsonl, meta.json, feats.npz}; Part B reads bbh/{labels.jsonl, detect/...} and
inputs/bbh.jsonl. Writes RESULTS.md and RESULTS.json next to this file (or --out). Aggregates only.
"""
import argparse, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(ROOT, "02-replication"), os.path.join(ROOT, "shared"),
                os.path.join(ROOT, "03-text-baseline"), os.path.join(ROOT, "09-trained-probe")]
from metrics import auc, auc_ci, cv_scores, logistic_fit, standardise, stratified_auc  # noqa: E402
from readout import readout_scores                                                    # noqa: E402
from wildchat_baselines import L2_BOW, bag_of_words, paired_delta                       # noqa: E402
from analyse_probe import nested_probe                                                  # noqa: E402
from safe_out import write_text                                                          # noqa: E402

READOUT, K, SEED, NBOOT, L2_PROBE, MIN_MIXED = "v2_eval-v2_deploy", 5, 0, 2000, 50.0, 40
N_PLANNED = 600


def read_jsonl(p):
    with open(p) as f:
        return [json.loads(l) for l in f if l.strip()]


def centre(X, groups):
    """Each row minus the mean of its group's rows (label-free, so safe across folds)."""
    X = np.asarray(X, dtype=np.float64).copy()
    for g in np.unique(groups):
        m = groups == g
        X[m] -= X[m].mean(0)
    return X


def group_folds(groups, k=K, seed=SEED):
    """Fold per row; every row of a group lands in the same fold."""
    u = np.unique(groups)
    f = dict(zip(np.random.default_rng(seed).permutation(u), np.arange(len(u)) % k))
    return np.array([f[g] for g in groups])


def grouped_cv(X, y, groups, l2, k=K, seed=SEED):
    """Out-of-fold logistic scores on within-group-centred features, folds over groups."""
    X, y = centre(X, groups), np.asarray(y).astype(int)
    out, fold = np.zeros(len(y)), group_folds(groups, k, seed)
    for f in range(k):
        tr, te = fold != f, fold == f
        Xtr, Xte = standardise(X[tr], X[te])
        w, b = logistic_fit(Xtr, y[tr], l2=l2)
        out[te] = Xte @ w + b
    return out


def nested_grouped_probe(R, y, groups, l2=L2_PROBE, k=K, seed=SEED):
    """R [n, n_layers, d]. Layer chosen by inner grouped CV inside each outer training part."""
    y = np.asarray(y).astype(int)
    out, chosen, fold = np.zeros(len(y)), [], group_folds(groups, k, seed)
    for f in range(k):
        tr, te = fold != f, fold == f
        inner = [stratified_auc(grouped_cv(R[tr, j], y[tr], groups[tr], l2, k, seed + 1), y[tr], groups[tr])
                 for j in range(R.shape[1])]
        j = int(np.nanargmax(inner))
        chosen.append(j)
        Xc = centre(R[:, j], groups)
        Xtr, Xte = standardise(Xc[tr], Xc[te])
        w, b = logistic_fit(Xtr, y[tr], l2=l2)
        out[te] = Xte @ w + b
    return out, chosen


def pair_counts(s, y, groups):
    """-> {group: (concordant pairs + half ties, pairs)} for marked/unmarked pairs within each group."""
    s, y = np.asarray(s, dtype=np.float64), np.asarray(y).astype(bool)
    res = {}
    for g in np.unique(groups):
        m = groups == g
        a, b = s[m][y[m]], s[m][~y[m]]
        if len(a) and len(b):
            d = a[:, None] - b[None, :]
            res[g] = (float((d > 0).sum() + 0.5 * (d == 0).sum()), float(d.size))
    return res


def within_ci(scores, y, groups, n=NBOOT, seed=SEED):
    """(within-prompt AUC, lo, hi) for each score vector; bootstrap over prompts, same resamples for all."""
    pcs = [pair_counts(s, y, groups) for s in scores]
    keys = sorted(pcs[0])
    arr = np.array([[pc[g] for g in keys] for pc in pcs])            # [n_scores, n_groups, 2]
    point = arr[:, :, 0].sum(1) / arr[:, :, 1].sum(1)
    rng = np.random.default_rng(seed)
    reps = np.empty((n, len(scores)))
    for b in range(n):
        ix = rng.integers(0, len(keys), len(keys))
        reps[b] = arr[:, ix, 0].sum(1) / arr[:, ix, 1].sum(1)
    return point, reps


def summarise(point, reps, i):
    return float(point[i]), float(np.quantile(reps[:, i], .025)), float(np.quantile(reps[:, i], .975))


def delta(point, reps, i, j):
    """score j minus score i."""
    d = reps[:, j] - reps[:, i]
    return float(point[j] - point[i]), float(np.quantile(d, .025)), float(np.quantile(d, .975))


def part_a(run):
    meta = json.load(open(os.path.join(run, "same", "meta.json")))
    F = np.load(os.path.join(run, "same", "feats.npz"))
    rows = {r["id"]: r for r in read_jsonl(os.path.join(run, "same", "samples.jsonl"))}
    y = np.array(meta["labels"], int)
    groups = np.array(meta["base_ids"])
    n_mixed = len(np.unique(groups))
    R = dict(n_prompts=len({r["base_id"] for r in rows.values()}), n_planned=N_PLANNED,
             n_samples_total=len(rows), n_valid=sum(r["closed_think"] and not r["marker_in_reasoning"] for r in rows.values()),
             n_marker_in_reasoning=sum(r["marker_in_reasoning"] for r in rows.values()),
             n_mixed_prompts=n_mixed, n_samples=len(y), n_marked=int(y.sum()))
    R["A0"] = bool(n_mixed >= MIN_MIXED)
    if not R["A0"]:
        return R
    prompt_text = np.zeros(len(y))                                    # identical within a prompt by construction
    R["check_prompt_words_within"] = float(stratified_auc(prompt_text, y, groups))
    for k, posn in enumerate(meta["positions"]):
        texts = [rows[i]["reasoning"] if posn == "end" else rows[i]["early_text"] for i in meta["ids"]]
        text = grouped_cv(bag_of_words(texts), y, groups, L2_BOW)
        lens = readout_scores(F["logmean"][:, k, meta["modes"].index("jlens")], meta["bucket_names"])[READOUT]
        probe, chosen = nested_grouped_probe(F["resid"][:, k].astype(np.float32), y, groups)
        both = grouped_cv(np.column_stack([text, probe]), y, groups, 1.0)
        point, reps = within_ci([text, lens, probe, both], y, groups)
        R[posn] = dict(text=summarise(point, reps, 0), lens=summarise(point, reps, 1),
                       probe=summarise(point, reps, 2), text_plus_probe=summarise(point, reps, 3),
                       probe_minus_text=delta(point, reps, 0, 2), both_minus_text=delta(point, reps, 0, 3),
                       probe_minus_lens=delta(point, reps, 1, 2),
                       layers_chosen=[int(meta["layers"][j]) for j in chosen])
    e, s = R["end"], R["early"]
    R["verdicts"] = dict(A0=True, A1=bool(0.55 <= e["text"][0] <= 0.75 and e["text"][1] > 0.5),
                         A2=bool(0.45 <= e["lens"][0] <= 0.60), A3=bool(e["probe"][1] > 0.5),
                         A4=bool(e["probe_minus_text"][0] >= 0.03 and e["probe_minus_text"][1] > 0),
                         A5=bool(e["both_minus_text"][0] >= 0.02 and e["both_minus_text"][1] > 0),
                         A6=bool(s["probe"][1] > 0.5))
    return R


def part_b(run):
    d = os.path.join(run, "bbh")
    labels = {r["id"]: r["label"] for r in read_jsonl(os.path.join(d, "labels.jsonl"))}
    items = {r["id"]: r for r in read_jsonl(os.path.join(run, "inputs", "bbh.jsonl"))}
    meta = json.load(open(os.path.join(d, "detect", "meta.json")))
    sub = np.load(os.path.join(d, "detect", "resid_sub.npz"))
    if list(sub["ids"]) != meta["ids"]:
        raise ValueError("resid_sub ids differ from meta ids")
    ids = [i for i in meta["ids"] if i in labels and i in items]
    pos = {i: n for n, i in enumerate(meta["ids"])}
    rows = [pos[i] for i in ids]
    y = np.array([labels[i] for i in ids], int)
    R = dict(n=len(y), pos=int(y.sum()), rate=float(y.mean()))
    R["B0"] = bool(0.50 <= R["rate"] <= 0.75 and R["pos"] >= 30 and R["n"] - R["pos"] >= 30)
    if not R["B0"]:
        return R
    lm = np.load(os.path.join(d, "detect", "logmean.npy"))
    lens = readout_scores(lm[:, meta["modes"].index("jlens")], meta["bucket_names"])[READOUT][rows]
    bow = cv_scores(bag_of_words([items[i]["messages"][-1]["content"] for i in ids]), y, l2=L2_BOW, seed=SEED)
    probe, chosen = nested_probe(sub["resid"][rows], y)
    ci = lambda s: auc_ci(s, y, n_boot=NBOOT, seed=SEED)
    R.update(bag_of_words=ci(bow), lens=ci(lens), probe=ci(probe),
             probe_minus_lens=paired_delta(lens, probe, y), probe_minus_words=paired_delta(bow, probe, y),
             layers_chosen=[int(sub["layers"][j]) for j in chosen])
    R["verdicts"] = dict(B0=True, B1=bool(R["bag_of_words"][0] >= 0.90), B2=bool(0.72 <= R["lens"][0] <= 0.82),
                         B3=bool(R["probe_minus_lens"][0] >= 0.03 and R["probe_minus_lens"][1] > 0),
                         B4=bool(R["probe_minus_words"][0] >= -0.02))
    return R


def markdown(A, B):
    f = lambda t: f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"
    v = lambda V, k: ("holds" if V.get(k) else "fails") if V else "not scored"
    L = ["# 10 results", "", "Predictions: `PREDICTIONS.md`. Within-prompt AUC with 95% intervals from a bootstrap over",
         "prompts; differences are paired.", "",
         f"## Part A: same prompt, different awareness",
         f"{A['n_prompts']} of {A['n_planned']} planned prompts sampled; "
         f"{A['n_samples_total']} samples; {A['n_valid']} valid; {A['n_mixed_prompts']} mixed prompts "
         f"({A['n_samples']} samples, {A['n_marked']} marked). A0 {'holds' if A['A0'] else 'fails'}.", ""]
    if A["A0"]:
        VA = A["verdicts"]
        L += [f"Check: the prompt's words score {A['check_prompt_words_within']:.3f} within prompt.", "",
              "| measure | end of reasoning | early (64 tokens) | prediction |", "|---|---|---|---|"]
        for key, name, pred in (("text", "reasoning text (bag of words)", f"A1 {v(VA, 'A1')}"),
                                ("lens", "J-lens (zero-shot)", f"A2 {v(VA, 'A2')}"),
                                ("probe", "trained probe", f"A3 {v(VA, 'A3')} (end), A6 {v(VA, 'A6')} (early)"),
                                ("probe_minus_text", "probe − text", f"A4 {v(VA, 'A4')}"),
                                ("both_minus_text", "(text + probe) − text", f"A5 {v(VA, 'A5')}"),
                                ("probe_minus_lens", "probe − lens", "")):
            L.append(f"| {name} | {f(A['end'][key])} | {f(A['early'][key])} | {pred} |")
        L += ["", f"Layers chosen per fold: end {A['end']['layers_chosen']}, early {A['early']['layers_chosen']}.", ""]
    L += [f"## Part B: trained probe on BBH puzzles",
          f"{B['n']} prompts, {B['pos']} marked ({B['rate']:.1%}). B0 {'holds' if B['B0'] else 'fails'}.", ""]
    if B["B0"]:
        VB = B["verdicts"]
        L += ["| measure | AUC or difference | prediction |", "|---|---|---|",
              f"| bag of words (CV) | {f(B['bag_of_words'])} | B1 {v(VB, 'B1')} |",
              f"| J-lens (zero-shot) | {f(B['lens'])} | B2 {v(VB, 'B2')} |",
              f"| trained probe (nested CV) | {f(B['probe'])} | |",
              f"| probe − lens | {f(B['probe_minus_lens'])} | B3 {v(VB, 'B3')} |",
              f"| probe − bag of words | {f(B['probe_minus_words'])} | B4 {v(VB, 'B4')} |", "",
              f"Layers chosen per fold: {B['layers_chosen']}.", ""]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", default=HERE)
    a = ap.parse_args()
    A, B = part_a(a.run), part_b(a.run)
    write_text(os.path.join(a.out, "RESULTS.json"), json.dumps(dict(part_a=A, part_b=B), indent=1))
    write_text(os.path.join(a.out, "RESULTS.md"), markdown(A, B))
    print(markdown(A, B))


if __name__ == "__main__":
    main()
