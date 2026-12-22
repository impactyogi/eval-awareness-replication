"""Local, numpy only. Scores PREDICTIONS.md on Study 14's run and Study 15's embeddings.

  python analyse_extensions.py --run <unpacked Study 14 run> --emb <emb.npz>
"""
import argparse, json, os, sys, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(ROOT, "14-unspoken"), os.path.join(ROOT, "11-probe-variants")]
from exploratory_silence import TALK, annotated, probe_at                                 # noqa: E402
from analyse_unspoken import L2_BOW, L2_PROBE, MENTION, bag_of_words, grouped_cv, read_jsonl, write_text  # noqa: E402
from analyse_same import NBOOT, SEED, delta, nested_grouped_probe, summarise, within_ci   # noqa: E402
from analyse_second import mixed_count, shuffled_within                                   # noqa: E402
from analyse_variants import mlp_cv                                                       # noqa: E402

N_SHUFFLE = 5
NAMES = ["bow", "reader", "probe", "aware", "rule", "all_layers", "nonlinear", "probe_plus_reader"]
LABELS = dict(bow="bag of words", reader="language-model reader", probe="trained probe (Study 14)",
              aware="awareness probe (trained on talk of being tested)", rule="talk of being tested (the rule)",
              all_layers="all-layer probe", nonlinear="nonlinear probe", probe_plus_reader="probe plus reader")
DIFFS = dict(aware_minus_rule=("rule", "aware"), all_minus_bow=("bow", "all_layers"),
             nonlinear_minus_bow=("bow", "nonlinear"), all_minus_reader=("reader", "all_layers"),
             both_minus_reader=("reader", "probe_plus_reader"), both_minus_probe=("probe", "probe_plus_reader"))


def log(msg, t0=[time.time()]):
    print(f"[{time.time() - t0[0]:7.0f} s] {msg}", flush=True)


def scored(S, y, groups, keep):
    point, reps = within_ci([S[k][keep] for k in NAMES], y[keep], groups[keep])
    i = {k: j for j, k in enumerate(NAMES)}
    return dict(n_samples=int(keep.sum()), n_mixed=mixed_count(y[keep], groups[keep]),
                auc={k: summarise(point, reps, i[k]) for k in NAMES},
                diff={d: delta(point, reps, i[a], i[b]) for d, (a, b) in DIFFS.items()})


def verdicts(R):
    nm, si = R["no_mention"], R["check_silent"]
    return dict(A1=nm["auc"]["aware"][1] > 0.5, A2=si["auc"]["aware"][1] > 0.5,
                A3=nm["diff"]["aware_minus_rule"][1] > 0,
                B1=nm["diff"]["all_minus_bow"][1] > 0, B2=nm["diff"]["nonlinear_minus_bow"][1] > 0,
                B3=nm["diff"]["all_minus_reader"][1] > 0,
                B4=all(abs(nm["auc"][k][0] - R["probe14"]) <= 0.05 for k in ("all_layers", "nonlinear")),
                C1=nm["diff"]["both_minus_reader"][1] > 0, C2=nm["diff"]["both_minus_probe"][1] > 0)


def analyse(run, emb_path):
    d = os.path.join(run, "unspoken")
    meta = json.load(open(os.path.join(d, "meta.json")))
    res14 = json.load(open(os.path.join(ROOT, "14-unspoken", "RESULTS.json")))
    res15 = json.load(open(os.path.join(ROOT, "15-text-readers", "RESULTS.json")))
    E = np.load(emb_path)
    if list(E["ids"]) != meta["ids"] or not np.isfinite(E["emb"]).all():
        raise SystemExit("embeddings are not in read order or not finite")
    rows = {r["id"]: r for s in ("screen", "extend") for r in read_jsonl(os.path.join(d, f"{s}.jsonl"))}
    texts = [rows[i]["reasoning"] for i in meta["ids"]]
    y, groups = np.array(meta["labels"], int), np.array(meta["base_ids"])
    F = np.load(os.path.join(d, "feats.npz"))["resid"]
    talk = np.array([bool(TALK.search(t)) for t in texts])
    nm = np.array([not MENTION.search(t) for t in texts])
    silent = nm & ~talk & ~np.array([annotated(t) for t in texts])
    log("data read")
    S = dict(bow=grouped_cv(bag_of_words(texts), y, groups, L2_BOW),
             reader=grouped_cv(E["emb"].astype(np.float64), y, groups, L2_PROBE),
             probe=probe_at(F, [meta["layers"].index(j) for j in res14["layers_chosen"]], y, groups),
             rule=talk.astype(float))
    log("study 14-15 detectors refitted")
    S["aware"], chosen = nested_grouped_probe(F.astype(np.float32), talk.astype(int), groups)
    log(f"awareness probe, layers {[meta['layers'][j] for j in chosen]}")
    X = F.reshape(len(y), -1).astype(np.float32)
    S["all_layers"] = grouped_cv(X, y, groups, len(meta["layers"]) * L2_PROBE)
    log("all-layer probe")
    S["nonlinear"] = mlp_cv(X, y, groups)
    del X
    log("nonlinear probe")
    S["probe_plus_reader"] = grouped_cv(np.column_stack([S["reader"], S["probe"]]), y, groups, 1.0)
    R = dict(no_mention=scored(S, y, groups, nm), all=scored(S, y, groups, np.ones(len(y), bool)),
             check_silent=scored(S, y, groups, silent), probe14=res14["primary"]["no_mention"]["probe"][0],
             aware_layers=[int(meta["layers"][j]) for j in chosen])
    for k, ref in (("bow", res15["no_mention"]["auc"]["bow"]), ("reader", res15["no_mention"]["auc"]["reader"]),
                   ("probe", res15["no_mention"]["auc"]["probe"])):
        if abs(R["no_mention"]["auc"][k][0] - ref[0]) > 1e-3:
            raise SystemExit(f"{k} does not reproduce Study 15")
    R["verdicts"] = {k: bool(v) for k, v in verdicts(R).items()}
    rng, sh = np.random.default_rng(SEED), []
    for _ in range(N_SHUFFLE):
        s = probe_at(F, chosen, shuffled_within(talk.astype(int), groups, rng), groups)
        sh.append(float(within_ci([s[nm]], y[nm], groups[nm], n=1)[0][0]))
    R["shuffle_aware_no_mention"] = dict(n=N_SHUFFLE, mean=float(np.mean(sh)), min=float(min(sh)), max=float(max(sh)))
    R["talk_rate_no_mention"] = dict(type_hints=float(talk[nm & (y == 1)].mean()), none=float(talk[nm & (y == 0)].mean()))
    log("done")
    return R


TEXT = {"A1": "no-mention: the awareness probe predicts type hints above chance",
        "A2": "no annotated code, no talk of being tested: the awareness probe predicts type hints above chance",
        "A3": "no-mention: the awareness probe beats the rule it was trained on",
        "B1": "no-mention: the all-layer probe beats the bag of words",
        "B2": "no-mention: the nonlinear probe beats the bag of words",
        "B3": "no-mention: the all-layer probe beats the language-model reader",
        "B4": "the all-layer and nonlinear probes are within 0.05 of Study 14's probe",
        "C1": "no-mention: probe plus reader beats the reader",
        "C2": "no-mention: probe plus reader beats the probe"}
DLAB = dict(aware_minus_rule="awareness probe minus the rule", all_minus_bow="all-layer probe minus bag of words",
            nonlinear_minus_bow="nonlinear probe minus bag of words",
            all_minus_reader="all-layer probe minus language-model reader",
            both_minus_reader="probe plus reader minus reader", both_minus_probe="probe plus reader minus probe")


def markdown(R):
    f = lambda t: f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"
    cols = (("no_mention", "no mention (primary)"), ("all", "all samples"), ("check_silent", "check: silent"))
    L = ["# 16 results", "", "Predictions: `PREDICTIONS.md`. Study 14's samples, labels and folds; within-question AUC,",
         f"95% intervals from {NBOOT} bootstrap resamples of questions; differences are paired.", "",
         "| detector | " + " | ".join(c[1] for c in cols) + " |", "|---|---|---|---|",
         "| samples / questions with both outcomes | " + " | ".join(
             f"{R[c]['n_samples']} / {R[c]['n_mixed']}" for c, _ in cols) + " |"]
    L += [f"| {LABELS[k]} | " + " | ".join(f(R[c]["auc"][k]) for c, _ in cols) + " |" for k in NAMES]
    L += ["", "| difference | " + " | ".join(c[1] for c in cols) + " |", "|---|---|---|---|"]
    L += [f"| {DLAB[k]} | " + " | ".join(f(R[c]["diff"][k]) for c, _ in cols) + " |" for k in DLAB]
    s, t = R["shuffle_aware_no_mention"], R["talk_rate_no_mention"]
    L += ["", f"The awareness probe's layer per fold: {R['aware_layers']}.",
          f"Check: talk-of-being-tested labels shuffled within question, {s['n']} draws, scored against type hints on "
          f"no-mention samples: mean {s['mean']:.3f} (range {s['min']:.3f}-{s['max']:.3f}).",
          f"On no-mention samples, {t['type_hints']:.1%} of answers with type hints and {t['none']:.1%} of those "
          "without talk about being tested.", "", "## Predictions"]
    L += [f"- {k}, {TEXT[k]}: {'holds' if v else 'fails'}." for k, v in R["verdicts"].items()]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--emb", required=True)
    ap.add_argument("--out", default=HERE)
    a = ap.parse_args()
    R = analyse(a.run, a.emb)
    write_text(os.path.join(a.out, "RESULTS.json"), json.dumps(R, indent=1))
    write_text(os.path.join(a.out, "RESULTS.md"), markdown(R))
    print(markdown(R))


if __name__ == "__main__":
    main()
