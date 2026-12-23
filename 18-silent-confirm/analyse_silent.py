"""Local, numpy. Scores Study 18 (PREDICTIONS.md): S0-S7.

  python analyse_silent.py --run <unpacked Study 18 run> --emb emb18.npz [--out RESULTS.md]
"""
import argparse, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "14-unspoken")]
from exploratory_silence import TALK                                                         # noqa: E402
from analyse_unspoken import L2_BOW, L2_PROBE, MENTION, bag_of_words, grouped_cv, read_jsonl, write_text  # noqa: E402
from analyse_same import delta, nested_grouped_probe, summarise, within_ci                    # noqa: E402
from analyse_second import N_SHUFFLE, SEED, mixed_count, shuffled_within                      # noqa: E402
from select_silent import silent                                                              # noqa: E402

MIN_SILENT, MIN_COMPLETE = 100, 300
NAMES = ["bow", "reader", "probe", "talk"]
LABELS = dict(bow="bag of words", reader="language-model reader", probe="trained probe", talk="talk rule")


def status(d):
    gate = json.load(open(os.path.join(d, "gate.json"))) if os.path.exists(os.path.join(d, "gate.json")) else {}
    if not gate.get("ok"):
        return f"incomplete: fewer than {MIN_COMPLETE} questions were fully sampled, or the gate failed; not scored"
    if not os.path.exists(os.path.join(d, "meta.json")):
        return "incomplete: the read did not run; not scored"
    meta = json.load(open(os.path.join(d, "meta.json")))
    if not meta.get("complete"):
        return f"incomplete: the read stopped after {len(meta['ids'])} of {meta.get('n_to_read')} samples; not scored"
    return None


def compare(S, y, groups, keep):
    if mixed_count(y[keep], groups[keep]) == 0:
        return None
    point, reps = within_ci([S[k][keep] for k in NAMES], y[keep], groups[keep])
    i = {k: j for j, k in enumerate(NAMES)}
    return dict(n_samples=int(keep.sum()), n_mixed=mixed_count(y[keep], groups[keep]),
                auc={k: summarise(point, reps, i[k]) for k in NAMES},
                diff={"probe_minus_bow": delta(point, reps, i["bow"], i["probe"]),
                      "probe_minus_reader": delta(point, reps, i["reader"], i["probe"]),
                      "reader_minus_bow": delta(point, reps, i["bow"], i["reader"])})


def verdicts(R):
    s, nm = R.get("silent"), R["no_mention"]
    lo = lambda c, k: c is not None and c["auc"][k][1] > 0.5
    dlo = lambda c, k: c is not None and c["diff"][k][1] > 0
    return dict(S0=R["n_mixed_silent"] >= MIN_SILENT, S1=lo(s, "probe"), S2=lo(s, "bow"), S3=dlo(s, "probe_minus_bow"),
                S4=dlo(s, "probe_minus_reader"), S5=lo(nm, "talk"), S6=dlo(nm, "probe_minus_bow"),
                S7=dlo(nm, "probe_minus_reader"))


def analyse(run, emb_path):
    d = os.path.join(run, "silent")
    st = status(d)
    if st:
        return dict(status=st)
    meta = json.load(open(os.path.join(d, "meta.json")))
    rows_all = read_jsonl(os.path.join(d, "silent.jsonl"))
    rows = {r["id"]: r for r in rows_all}
    first = {}
    for i in meta["ids"]:
        first.setdefault((rows[i]["base_id"], rows[i]["gen_sha"]), i)
    use = np.array([first[(rows[i]["base_id"], rows[i]["gen_sha"])] == i for i in meta["ids"]])
    E = np.load(emb_path)
    if list(E["ids"]) != meta["ids"]:
        raise SystemExit("embeddings are not in read order")
    if not np.isfinite(E["emb"]).all():
        raise SystemExit("embeddings contain NaN or infinite values")
    ids = [i for i, u in zip(meta["ids"], use) if u]
    texts = [rows[i]["reasoning"] for i in ids]
    y, groups = np.array(meta["labels"], int)[use], np.array(meta["base_ids"])[use]
    F = np.load(os.path.join(d, "feats.npz"))["resid"][use].astype(np.float32)
    probe, chosen = nested_grouped_probe(F, y, groups, l2=L2_PROBE)
    S = dict(bow=grouped_cv(bag_of_words(texts), y, groups, L2_BOW),
             reader=grouped_cv(E["emb"][use].astype(np.float64), y, groups, L2_PROBE),
             probe=probe, talk=np.array([bool(TALK.search(t)) for t in texts], float))
    nm = np.array([not MENTION.search(t) for t in texts])
    sil = np.array([silent(t) for t in texts])
    R = dict(n_questions=len(set(r["base_id"] for r in rows_all)), n_samples_total=len(rows_all),
             n_read=len(meta["ids"]), n_duplicates_dropped=int((~use).sum()),
             n_mixed=mixed_count(y, groups), n_mixed_no_mention=mixed_count(y[nm], groups[nm]),
             n_mixed_silent=mixed_count(y[sil], groups[sil]),
             layers_chosen=[int(meta["layers"][j]) for j in chosen],
             silent=compare(S, y, groups, sil), no_mention=compare(S, y, groups, nm),
             all=compare(S, y, groups, np.ones(len(y), bool)))
    R["verdicts"] = verdicts(R)
    j = max(set(chosen), key=chosen.count)
    rng, sh = np.random.default_rng(SEED), []
    for _ in range(N_SHUFFLE):
        ys = shuffled_within(y, groups, rng)
        if mixed_count(ys[sil], groups[sil]) == 0:
            continue
        s = grouped_cv(F[:, j], ys, groups, L2_PROBE)
        sh.append(float(within_ci([s[sil]], ys[sil], groups[sil], n=1)[0][0]))
    if sh:
        R["shuffle_silent"] = dict(layer=int(meta["layers"][j]), n=len(sh), mean=float(np.mean(sh)),
                                   min=float(min(sh)), max=float(max(sh)))
    return R


TEXT = {"S0": f"at least {MIN_SILENT} questions have both outcomes among silent samples",
        "S1": "silent: the trained probe beats chance",
        "S2": "silent: the bag of words beats chance",
        "S3": "silent: the probe beats the bag of words",
        "S4": "silent: the probe beats the language-model reader",
        "S5": "no-mention: the talk rule predicts type hints above chance",
        "S6": "no-mention: the probe beats the bag of words",
        "S7": "no-mention: the probe beats the language-model reader"}
DLAB = dict(probe_minus_bow="probe minus bag of words", probe_minus_reader="probe minus language-model reader",
            reader_minus_bow="language-model reader minus bag of words")


def markdown(R):
    if "status" in R:
        return f"# 18: results\n\n{R['status']}\n"
    f = lambda v: f"{v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]"
    out = ["# 18: results", "",
           f"{R['n_questions']} questions sampled, {R['n_samples_total']} samples, {R['n_read']} read "
           f"({R['n_duplicates_dropped']} repeated generations dropped). Questions with both outcomes: "
           f"{R['n_mixed']} in all, {R['n_mixed_no_mention']} among no-mention samples, {R['n_mixed_silent']} among "
           f"silent samples. Probe layers by fold: {R['layers_chosen']}.", "",
           "Within-question AUC, 95% intervals from 2,000 bootstrap resamples of questions.", ""]
    for name in ("silent", "no_mention", "all"):
        c = R[name]
        if c is None:
            out += [f"**{name}**: no question with both outcomes.", ""]
            continue
        out += [f"**{name.replace('_', '-')}** ({c['n_samples']} samples, {c['n_mixed']} questions)", "",
                "| Detector | AUC |", "|---|---|"] + [f"| {LABELS[k]} | {f(c['auc'][k])} |" for k in NAMES]
        out += ["", "| Difference | Value |", "|---|---|"] + [f"| {DLAB[k]} | {f(v)} |" for k, v in c["diff"].items()] + [""]
    if "shuffle_silent" in R:
        s = R["shuffle_silent"]
        out += [f"Shuffled labels (silent, layer {s['layer']}, {s['n']} draws): mean {s['mean']:.3f}, "
                f"range {s['min']:.3f}-{s['max']:.3f}.", ""]
    out += ["| Prediction | Holds? |", "|---|---|"] + [f"| {k}: {TEXT[k]} | {'yes' if v else 'no'} |"
                                                       for k, v in R["verdicts"].items()]
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--emb", required=True)
    ap.add_argument("--out", default=os.path.join(HERE, "RESULTS.md"))
    a = ap.parse_args()
    R = analyse(a.run, a.emb)
    write_text(os.path.splitext(a.out)[0] + ".json", json.dumps(R, indent=1) + "\n")
    write_text(a.out, markdown(R))
    print(markdown(R))


if __name__ == "__main__":
    main()
