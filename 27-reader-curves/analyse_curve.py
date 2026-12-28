"""Local, numpy only. Scores PREDICTIONS.md: the fine-tuned reader's gain from four times the data on both models.

  python analyse_curve.py --nemotron <unpacked Study 14 run> --sixth <Study 24 oof.npz> --n24 <1/24 oof.npz>
                          --donnelly <unpacked Study 10 run> --full <Study 21 oof.npz> --quarter <1/4 oof.npz>
"""
import argparse, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(ROOT, "14-unspoken"), os.path.join(ROOT, "10-same-prompt")]
from exploratory_silence import probe_at                                                       # noqa: E402
from analyse_unspoken import MENTION, read_jsonl, write_text                                   # noqa: E402
from analyse_same import NBOOT, delta, nested_grouped_probe, summarise, within_ci             # noqa: E402

TOL = 1e-3


def load_oof(path, ids, name):
    T = np.load(path)
    if list(T["ids"]) != list(ids) or not np.isfinite(T["oof"]).all():
        raise SystemExit(f"{name} scores are not in read order or not finite")
    return T["oof"].astype(np.float64)


def block(S, names, y, groups):
    """AUCs, gain (larger minus smaller) and each reader minus the probe; also the gain's bootstrap draws."""
    point, reps = within_ci([S[k] for k in names], y, groups)
    i = {k: j for j, k in enumerate(names)}
    out = dict(n_samples=int(len(y)), auc={k: summarise(point, reps, i[k]) for k in names},
               gain=delta(point, reps, i["smaller"], i["larger"]),
               smaller_minus_probe=delta(point, reps, i["probe"], i["smaller"]),
               larger_minus_probe=delta(point, reps, i["probe"], i["larger"]))
    return out, reps[:, i["larger"]] - reps[:, i["smaller"]], point[i["larger"]] - point[i["smaller"]]


def nemotron(run, p_sixth, p_n24):
    d = os.path.join(run, "unspoken")
    meta = json.load(open(os.path.join(d, "meta.json")))
    res14 = json.load(open(os.path.join(ROOT, "14-unspoken", "RESULTS.json")))
    res24 = json.load(open(os.path.join(ROOT, "24-reader-data-size", "RESULTS.json")))
    rows = {r["id"]: r for s in ("screen", "extend") for r in read_jsonl(os.path.join(d, f"{s}.jsonl"))}
    texts = [rows[i]["reasoning"] for i in meta["ids"]]
    y, groups = np.array(meta["labels"], int), np.array(meta["base_ids"])
    S = dict(larger=load_oof(p_sixth, meta["ids"], "sixth-data"), smaller=load_oof(p_n24, meta["ids"], "24th-data"))
    S["probe"] = probe_at(np.load(os.path.join(d, "feats.npz"))["resid"], [meta["layers"].index(j) for j in res14["layers_chosen"]], y, groups)
    nm = np.array([not MENTION.search(t) for t in texts])
    S = {k: v[nm] for k, v in S.items()}
    out, draws, point = block(S, ["probe", "smaller", "larger"], y[nm], groups[nm])
    for k, ref in (("probe", "probe"), ("larger", "small")):
        if abs(out["auc"][k][0] - res24["no_mention"]["auc"][ref][0]) > TOL:
            raise SystemExit(f"Nemotron {k} does not reproduce Study 24")
    return out, draws, point


def donnelly(run, p_full, p_quarter):
    meta = json.load(open(os.path.join(run, "same", "meta.json")))
    res21 = json.load(open(os.path.join(ROOT, "21-qwen-readers", "RESULTS.json")))
    y, groups = np.array(meta["labels"], int), np.array(meta["base_ids"])
    k = meta["positions"].index("end")
    probe, _ = nested_grouped_probe(np.load(os.path.join(run, "same", "feats.npz"))["resid"][:, k].astype(np.float32), y, groups)
    S = dict(probe=probe, larger=load_oof(p_full, meta["ids"], "full-data"), smaller=load_oof(p_quarter, meta["ids"], "quarter-data"))
    out, draws, point = block(S, ["probe", "smaller", "larger"], y, groups)
    for k, ref in (("probe", "probe"), ("larger", "tuned")):
        if abs(out["auc"][k][0] - res21["auc"][ref][0]) > TOL:
            raise SystemExit(f"Donnelly et al.'s {k} does not reproduce Study 21")
    return out, draws, point


def compare(n_draws, n_point, d_draws, d_point):
    """Donnelly minus Nemotron gain: point estimate and the 95% interval of the draw-by-draw difference."""
    diff = d_draws - n_draws
    return float(d_point - n_point), float(np.quantile(diff, .025)), float(np.quantile(diff, .975))


def verdicts(N, D, diff):
    return dict(L1=bool(N["gain"][1] > 0), L2=bool(D["gain"][1] > 0), L3=bool(diff[2] < 0))


def analyse(a):
    N, nd, npnt = nemotron(a.nemotron, a.sixth, a.n24)
    D, dd, dpnt = donnelly(a.donnelly, a.full, a.quarter)
    diff = compare(nd, npnt, dd, dpnt)
    return dict(nemotron=N, donnelly=D, donnelly_minus_nemotron_gain=diff, verdicts=verdicts(N, D, diff))


TEXT = {"L1": "Nemotron: the sixth-data reader beats the 24th-data reader",
        "L2": "Donnelly et al.'s model: the full-data reader beats the quarter-data reader",
        "L3": "the gain from four times the data is smaller on Donnelly et al.'s model than on Nemotron"}


def markdown(R):
    f = lambda t: f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"
    N, D = R["nemotron"], R["donnelly"]
    L = ["# 27 results", "", "Predictions: `PREDICTIONS.md`. Within-question AUC on Nemotron's no-mention samples (Study 14), within-prompt",
         f"AUC on Donnelly et al.'s model (Study 10's Part A); 95% intervals from {NBOOT} bootstrap resamples, paired within each model.", "",
         "| | Nemotron, no mention | Donnelly et al.'s model |", "|---|---|---|",
         f"| samples | {N['n_samples']} | {D['n_samples']} |",
         f"| trained probe | {f(N['auc']['probe'])} | {f(D['auc']['probe'])} |",
         f"| reader, smaller part (a 24th; a quarter) | {f(N['auc']['smaller'])} | {f(D['auc']['smaller'])} |",
         f"| reader, larger part (a sixth, Study 24; all, Study 21) | {f(N['auc']['larger'])} | {f(D['auc']['larger'])} |",
         f"| gain from four times the data | {f(N['gain'])} | {f(D['gain'])} |",
         f"| smaller reader minus probe | {f(N['smaller_minus_probe'])} | {f(D['smaller_minus_probe'])} |",
         f"| larger reader minus probe | {f(N['larger_minus_probe'])} | {f(D['larger_minus_probe'])} |", "",
         f"Gain on Donnelly et al.'s model minus gain on Nemotron: {f(R['donnelly_minus_nemotron_gain'])}.", "", "## Predictions"]
    L += [f"- {k}, {TEXT[k]}: {'holds' if v else 'fails'}." for k, v in R["verdicts"].items()]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    for k in ("nemotron", "sixth", "n24", "donnelly", "full", "quarter"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--out", default=HERE)
    a = ap.parse_args()
    R = analyse(a)
    write_text(os.path.join(a.out, "RESULTS.json"), json.dumps(R, indent=1))
    write_text(os.path.join(a.out, "RESULTS.md"), markdown(R))
    print(markdown(R))


if __name__ == "__main__":
    main()
