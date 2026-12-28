"""Local, numpy only. Exploratory, not pre-registered: the stronger probes of Studies 11 and 16 (all layers together,
nonlinear) beside the fine-tuned reader of Studies 17, 22 and 21.

  python exploratory_probes.py nemotron --run <Study 14 run> --tuned <Study 17 oof.npz> --tuned2 <Study 22 oof.npz>
  python exploratory_probes.py qwen --run <Study 10 run> --tuned <Study 21 oof.npz>

Each run writes its own block of EXPLORATORY.json (or --out), keeping the other's, and prints the differences shown in EXPLORATORY.md.
"""
import argparse, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(ROOT, "14-unspoken"), os.path.join(ROOT, "10-same-prompt"),
                os.path.join(ROOT, "11-probe-variants")]
from analyse_unspoken import MENTION                                                      # noqa: E402
from analyse_same import L2_PROBE, delta, grouped_cv, nested_grouped_probe, read_jsonl, summarise, within_ci, write_text  # noqa: E402
from analyse_variants import mlp_cv                                                       # noqa: E402
from exploratory_silence import probe_at                                                  # noqa: E402

PROBES = ("probe", "all_layers", "nonlinear")
BLOCK = dict(nemotron="nemotron_no_mention", qwen="donnelly")


def tuned_scores(path, ids):
    T = np.load(path)
    if list(T["ids"]) != list(ids) or not np.isfinite(T["oof"]).all():
        raise SystemExit(f"{path}: not in read order, or not finite")
    return T["oof"].astype(np.float64)


def compare(S, y, groups, keep):
    names = list(S)
    point, reps = within_ci([S[k][keep] for k in names], y[keep], groups[keep])
    i = {k: j for j, k in enumerate(names)}
    return dict(n_samples=int(keep.sum()), auc={k: summarise(point, reps, i[k]) for k in names},
                diff={f"{p}_minus_{t}": delta(point, reps, i[t], i[p])
                      for t in names if t.startswith("tuned") for p in PROBES})


def check(R, refs):
    for k, ref in refs.items():
        if abs(R["auc"][k][0] - ref) > 1e-3:
            raise SystemExit(f"{k} does not reproduce the earlier study: {R['auc'][k][0]:.4f} against {ref:.4f}")


def saved(folder):
    return json.load(open(os.path.join(ROOT, folder, "RESULTS.json")))


def nemotron(a):
    d = os.path.join(a.run, "unspoken")
    meta = json.load(open(os.path.join(d, "meta.json")))
    rows = {r["id"]: r for s in ("screen", "extend") for r in read_jsonl(os.path.join(d, f"{s}.jsonl"))}
    y, groups = np.array(meta["labels"], int), np.array(meta["base_ids"])
    keep = np.array([not MENTION.search(rows[i]["reasoning"]) for i in meta["ids"]])
    F = np.load(os.path.join(d, "feats.npz"))["resid"]
    S = dict(tuned=tuned_scores(a.tuned, meta["ids"]), tuned_seed2=tuned_scores(a.tuned2, meta["ids"]),
             probe=probe_at(F, [meta["layers"].index(j) for j in saved("14-unspoken")["layers_chosen"]], y, groups))
    X = F.reshape(len(y), -1).astype(np.float32)
    del F
    S["all_layers"] = grouped_cv(X, y, groups, len(meta["layers"]) * L2_PROBE)
    S["nonlinear"] = mlp_cv(X, y, groups)
    R = compare(S, y, groups, keep)
    s16, s17 = saved("16-probe-extensions")["no_mention"]["auc"], saved("17-tuned-reader")["no_mention"]["auc"]
    s22 = saved("22-reader-seed")["no_mention"]["auc"]
    check(R, dict(tuned=s17["tuned"][0], tuned_seed2=s22["seed1"][0], probe=s17["probe"][0], all_layers=s16["all_layers"][0],
                  nonlinear=s16["nonlinear"][0]))
    return R


def qwen(a):
    meta = json.load(open(os.path.join(a.run, "same", "meta.json")))
    y, groups = np.array(meta["labels"], int), np.array(meta["base_ids"])
    F = np.load(os.path.join(a.run, "same", "feats.npz"))["resid"][:, meta["positions"].index("end")].astype(np.float32)
    X = F.reshape(len(y), -1)
    S = dict(tuned=tuned_scores(a.tuned, meta["ids"]), probe=nested_grouped_probe(F, y, groups)[0],
             all_layers=grouped_cv(X, y, groups, len(meta["layers"]) * L2_PROBE), nonlinear=mlp_cv(X, y, groups))
    R = compare(S, y, groups, np.ones(len(y), bool))
    s11, s21 = saved("11-probe-variants")["end"]["variants"], saved("21-qwen-readers")["auc"]
    check(R, dict(tuned=s21["tuned"][0], probe=s21["probe"][0], all_layers=s11["all_layers"]["auc"][0],
                  nonlinear=s11["nonlinear"]["auc"][0]))
    return R


def save(path, model, R):
    A = json.load(open(path)) if os.path.exists(path) else {}
    A[BLOCK[model]] = R
    write_text(path, json.dumps({k: A[k] for k in BLOCK.values() if k in A}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=("nemotron", "qwen"))
    ap.add_argument("--run", required=True)
    ap.add_argument("--tuned", required=True)
    ap.add_argument("--tuned2")
    ap.add_argument("--out", default=os.path.join(HERE, "EXPLORATORY.json"))
    a = ap.parse_args()
    if a.model == "nemotron" and not a.tuned2:
        ap.error("nemotron needs --tuned2")
    R = dict(nemotron=nemotron, qwen=qwen)[a.model](a)
    save(a.out, a.model, R)
    for k, v in R["diff"].items():
        print(f"{k}: {v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]")


if __name__ == "__main__":
    main()
