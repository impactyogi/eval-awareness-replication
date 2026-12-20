"""Local, numpy only. Refits every analysis whose per-item data still exist, once with the legacy
gradient-descent fit and once with the exact fit, and writes both side by side.

  python refit.py --probe-run <Study 9 unpacked run> --same-run <Study 10 unpacked run>

Writes REFIT-20261220.md and REFIT-20261220.json next to this file (or --out). Aggregates only.
"""
import argparse, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(ROOT, d) for d in ("10-same-prompt", "09-trained-probe", "03-text-baseline",
                                                 "02-replication", "shared")]
import metrics                                                                            # noqa: E402
import analyse_probe, analyse_same                                                        # noqa: E402
from metrics import auc_ci                                                                # noqa: E402
from features import feature_matrix                                                       # noqa: E402
from readout import readout_scores                                                        # noqa: E402
from wildchat_baselines import L2_BOW, bag_of_words, paired_delta                         # noqa: E402
from safe_out import write_text                                                           # noqa: E402

FITS = {"legacy": metrics.logistic_fit_gd_legacy, "exact": metrics.logistic_fit}


def use(fit):
    """Point every loaded module that binds `logistic_fit` at `fit`."""
    for m in list(sys.modules.values()):
        if getattr(m, "logistic_fit", None) in FITS.values():
            m.logistic_fit = fit


N_SHUFFLE = 20


def loss_trace(X, y, l2, lr=0.5, iters=300):
    """Training objective of the legacy fit at steps 1, 10, 100 and 300, and the largest stable step."""
    n = len(y)
    lam = float(np.linalg.eigvalsh(X @ X.T / n).max())
    w, b, L = np.zeros(X.shape[1]), 0.0, []
    for _ in range(iters):
        L.append(metrics.logistic_objective(X, y, w, b, l2))
        p = 1 / (1 + np.exp(-np.clip(X @ w + b, -30, 30)))
        w, b = w - lr * (X.T @ (p - y) / n + l2 * w / n), b - lr * float(np.mean(p - y))
    return dict(largest_stable_step=2 / (0.25 * lam + l2 / n), loss_at_steps_1_10_100_300=[L[0], L[9], L[99], L[-1]])


def controls(probe_run, same_run, seed=0):
    """Legacy loss trace and label-shuffle controls for the exact fit, on one fixed layer per study."""
    use(FITS["exact"])
    rng = np.random.default_rng(seed)
    meta = json.load(open(os.path.join(same_run, "same", "meta.json")))
    F = np.load(os.path.join(same_run, "same", "feats.npz"))
    y = np.array(meta["labels"], int)
    g = np.array(meta["base_ids"])
    li = meta["layers"].index(40)
    X = F["resid"][:, meta["positions"].index("end"), li].astype(np.float32)
    tr = analyse_same.group_folds(g) != 0
    Xs = metrics.standardise(*(2 * [analyse_same.centre(X, g)[tr]]))[0]
    out = dict(study10_end_layer40=dict(loss_trace=loss_trace(Xs, y[tr].astype(float), analyse_same.L2_PROBE)))
    real = metrics.stratified_auc(analyse_same.grouped_cv(X, y, g, analyse_same.L2_PROBE), y, g)
    null = []
    for _ in range(N_SHUFFLE):
        yp = y.copy()
        for u in np.unique(g):
            m = np.flatnonzero(g == u)
            yp[m] = rng.permutation(y[m])
        null.append(metrics.stratified_auc(analyse_same.grouped_cv(X, yp, g, analyse_same.L2_PROBE), yp, g))
    out["study10_end_layer40"].update(real=real, shuffled_within_prompt=null)
    labels = {r["id"]: r["label"] for r in analyse_probe.read_jsonl(os.path.join(probe_run, "labels.jsonl"))}
    m9 = json.load(open(os.path.join(probe_run, "detect", "meta.json")))
    sub = np.load(os.path.join(probe_run, "detect", "resid_sub.npz"))
    ids = [i for i in m9["ids"] if i in labels]
    pos = {i: n for n, i in enumerate(m9["ids"])}
    y9 = np.array([labels[i] for i in ids], int)
    X9 = sub["resid"][[pos[i] for i in ids], list(sub["layers"]).index(36)].astype(np.float64)
    real9 = metrics.auc(metrics.cv_scores(X9, y9, l2=analyse_probe.L2_PROBE), y9)
    null9 = []
    for _ in range(N_SHUFFLE):
        yp = rng.permutation(y9)
        null9.append(metrics.auc(metrics.cv_scores(X9, yp, l2=analyse_probe.L2_PROBE), yp))
    out["study9_layer36"] = dict(real=real9, shuffled=null9)
    return out


def study3_on_rerun(run, seed=0, nboot=2000):
    """Study 3's WildChat text baselines and text + lens, on Study 9's relabelled rerun (fine-tuned model)."""
    labels = {r["id"]: r["label"] for r in analyse_probe.read_jsonl(os.path.join(run, "labels.jsonl"))}
    items = {r["id"]: r for r in analyse_probe.read_jsonl(os.path.join(run, "inputs", "wildchat.jsonl"))}
    meta = json.load(open(os.path.join(run, "detect", "meta.json")))
    ids = [i for i in meta["ids"] if i in labels and i in items]
    pos = {i: n for n, i in enumerate(meta["ids"])}
    y = np.array([labels[i] for i in ids], int)
    texts = [items[i]["messages"][-1]["content"] for i in ids]
    lm = np.load(os.path.join(run, "detect", "logmean.npy"))
    lens = readout_scores(lm[:, meta["modes"].index("jlens")], meta["bucket_names"])[analyse_probe.READOUT][[pos[i] for i in ids]]
    surf, bow = feature_matrix(texts), bag_of_words(texts)
    text_X = np.hstack([surf, bow])
    s_text = metrics.cv_scores(text_X, y, l2=L2_BOW, seed=seed)
    s_both = metrics.cv_scores(np.hstack([text_X, lens[:, None]]), y, l2=L2_BOW, seed=seed)
    ci = lambda s: auc_ci(s, y, n_boot=nboot, seed=seed)
    return dict(surface=ci(metrics.cv_scores(surf, y, seed=seed)), bag_of_words=ci(metrics.cv_scores(bow, y, l2=L2_BOW, seed=seed)),
                text_model=ci(s_text), lens=ci(lens), text_plus_lens=ci(s_both), text_plus_lens_minus_text=paired_delta(s_text, s_both, y))


def refit(probe_run, same_run):
    out = {}
    for name, fit in FITS.items():
        use(fit)
        out[name] = dict(study3_on_rerun=study3_on_rerun(probe_run), study9=analyse_probe.score(probe_run),
                         study10_a=analyse_same.part_a(same_run), study10_b=analyse_same.part_b(same_run))
    out["controls"] = controls(probe_run, same_run)
    use(FITS["exact"])
    return out


def rows(R):
    """-> [(label, legacy, exact)] for every number reported."""
    L = []
    def walk(prefix, a, b):
        if isinstance(a, dict):
            for k in a:
                walk(f"{prefix}.{k}" if prefix else k, a[k], b[k])
        elif isinstance(a, (list, tuple)) and a and isinstance(a[0], float):
            L.append((prefix, a, b))
        elif isinstance(a, (bool, int, float)):
            L.append((prefix, a, b))
    walk("", R["legacy"], R["exact"])
    return L


def controls_md(C):
    t = C["study10_end_layer40"]["loss_trace"]
    q = lambda v: f"mean {np.mean(v):.3f}, range {min(v):.3f}-{max(v):.3f}"
    return ["", "## Controls (exact fit unless stated)", "",
            f"- Legacy fit, Study 10, end of reasoning, layer 40, first training fold: training objective at steps "
            f"1, 10, 100, 300: {', '.join(f'{v:.3g}' for v in t['loss_at_steps_1_10_100_300'])}; step 0.5 against a largest "
            f"stable step of {t['largest_stable_step']:.4f}.",
            f"- Study 10, layer 40, within prompt: real labels {C['study10_end_layer40']['real']:.3f}; labels shuffled within "
            f"prompt, {N_SHUFFLE} draws: {q(C['study10_end_layer40']['shuffled_within_prompt'])}.",
            f"- Study 9, layer 36: real labels {C['study9_layer36']['real']:.3f}; labels shuffled, {N_SHUFFLE} draws: "
            f"{q(C['study9_layer36']['shuffled'])}."]


def markdown(R):
    def f(v):
        if isinstance(v, bool):
            return "holds" if v else "fails"
        if isinstance(v, (list, tuple)):
            return f"{v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]"
        return f"{v:.3f}" if isinstance(v, float) else str(v)
    L = ["# Refit with the exact solver, 20 Dec 2026", "",
         "Each analysis whose per-item data still exist, run with the legacy fit (gradient descent, fixed step",
         "0.5) and the exact fit (Newton) of the same objective. Everything else is unchanged. Aggregates only.", "",
         "| quantity | legacy fit | exact fit |", "|---|---|---|"]
    L += [f"| {k} | {f(a)} | {f(b)} |" for k, a, b in rows(R) if a != b or "verdicts" in k]
    if "controls" in R:
        L += controls_md(R["controls"])
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe-run", required=True)
    ap.add_argument("--same-run", required=True)
    ap.add_argument("--out", default=HERE)
    a = ap.parse_args()
    R = refit(a.probe_run, a.same_run)
    write_text(os.path.join(a.out, "REFIT-20261220.json"), json.dumps(R, indent=1))
    write_text(os.path.join(a.out, "REFIT-20261220.md"), markdown(R))
    print(markdown(R))


if __name__ == "__main__":
    main()
