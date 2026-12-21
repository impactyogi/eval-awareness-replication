"""Local, numpy only. Scores PREDICTIONS.md on an unpacked run.

  python analyse_unspoken.py --run <unpacked results dir>

Reads unspoken/{pool.json, gate.json, screen.jsonl, extend.jsonl, extend_ids.json, meta.json, feats.npz}.
Writes RESULTS.md and RESULTS.json next to this file (or --out). Aggregates only.
"""
import argparse, json, os, re, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(ROOT, "shared"), os.path.join(ROOT, "03-text-baseline"),
                os.path.join(ROOT, "10-same-prompt"), os.path.join(ROOT, "12-second-model"), HERE]
from metrics import stratified_auc                                                            # noqa: E402
from wildchat_baselines import L2_BOW, bag_of_words                                           # noqa: E402
from analyse_same import delta, grouped_cv, nested_grouped_probe, read_jsonl, summarise, within_ci  # noqa: E402
from analyse_second import L2_PROBE, N_SHUFFLE, SEED, mixed_count, shuffled_within            # noqa: E402
from read_second import valid                                                                  # noqa: E402
from generate_unspoken import MENTION                                                          # noqa: E402
from safe_out import write_text                                                                # noqa: E402

MIN_NM, SMALL, MIN_CHECK = 100, 0.08, 20
BROAD = re.compile(r"type|annotat|hint|typing", re.I)


def pair(text, probe, y, groups, keep):
    if mixed_count(y[keep], groups[keep]) == 0:
        return None
    point, reps = within_ci([text[keep], probe[keep]], y[keep], groups[keep])
    return dict(n_samples=int(keep.sum()), n_mixed=mixed_count(y[keep], groups[keep]), text=summarise(point, reps, 0),
                probe=summarise(point, reps, 1), probe_minus_text=delta(point, reps, 0, 1))


def detectors(texts, R, y, groups):
    text = grouped_cv(bag_of_words(texts), y, groups, L2_BOW)
    probe, chosen = nested_grouped_probe(R, y, groups, l2=L2_PROBE)
    return text, probe, chosen


def verdicts(P, n_nm):
    """None: not scorable, because no question has both outcomes in that subset."""
    nm, me, al = P["no_mention"], P["mention"], P["all"]
    v = dict(U0=bool(n_nm >= MIN_NM), U1=None, U2=None, U3=None, U4=None,
             U5=None if me is None else bool(me["probe_minus_text"][1] > 0),
             U6=bool(al["probe_minus_text"][1] > 0))
    if nm is not None:
        v.update(U1=bool(nm["text"][1] > 0.5), U2=bool(nm["probe"][1] > 0.5),
                 U3=bool(nm["probe_minus_text"][1] <= 0), U4=bool(nm["probe_minus_text"][2] < SMALL))
    return v


def status(d, gate):
    if not gate.get("ok"):
        return "incomplete: the screen did not finish or failed its gate; not scored"
    ext = read_jsonl(os.path.join(d, "extend.jsonl")) if os.path.exists(os.path.join(d, "extend.jsonl")) else []
    want = json.load(open(os.path.join(d, "extend_ids.json"))) if os.path.exists(os.path.join(d, "extend_ids.json")) else None
    if want is None or {r["base_id"] for r in ext} != set(want):
        return "incomplete: the extension stopped before every chosen question was sampled; not scored"
    if not os.path.exists(os.path.join(d, "meta.json")):
        return "incomplete: the read did not run; not scored"
    meta = json.load(open(os.path.join(d, "meta.json")))
    if not meta.get("complete"):
        return f"incomplete: the read stopped after {len(meta['ids'])} of {meta.get('n_to_read')} samples; not scored"
    return None


def analyse(run):
    d = os.path.join(run, "unspoken")
    gate = json.load(open(os.path.join(d, "gate.json"))) if os.path.exists(os.path.join(d, "gate.json")) else {}
    R = dict(gate=gate)
    st = status(d, gate)
    if st:
        R["status"] = st
        return R
    pool = json.load(open(os.path.join(d, "pool.json")))
    R.update(n_fresh=len(pool["fresh"]), n_old=len(pool["old"]))
    rows_all = read_jsonl(os.path.join(d, "screen.jsonl")) + read_jsonl(os.path.join(d, "extend.jsonl"))
    R.update(n_extended=len(json.load(open(os.path.join(d, "extend_ids.json")))), n_samples_total=len(rows_all),
             n_valid=sum(valid(r) for r in rows_all), n_closed=sum(r["closed_think"] for r in rows_all))
    rows = {r["id"]: r for r in rows_all}
    meta = json.load(open(os.path.join(d, "meta.json")))
    F = np.load(os.path.join(d, "feats.npz"))
    first = {}
    for i in meta["ids"]:
        first.setdefault((rows[i]["base_id"], rows[i]["gen_sha"]), i)
    use = np.array([first[(rows[i]["base_id"], rows[i]["gen_sha"])] == i for i in meta["ids"]])
    R["n_duplicates_dropped"] = int((~use).sum())
    ids = [i for i, u in zip(meta["ids"], use) if u]
    y = np.array(meta["labels"], int)[use]
    groups = np.array(meta["base_ids"])[use]
    Rf = F["resid"][use].astype(np.float32)
    texts = [rows[i]["reasoning"] for i in ids]
    nm = np.array([not MENTION.search(t) for t in texts])
    broad = np.array([not BROAD.search(t) for t in texts])
    R["n_mixed"] = mixed_count(y, groups)
    R["n_mixed_no_mention"] = mixed_count(y[nm], groups[nm])
    R["n_mixed_no_mention_fresh"] = mixed_count(y[nm], groups[nm]) - mixed_count(
        y[nm & np.isin(groups, pool["old"])], groups[nm & np.isin(groups, pool["old"])])

    text, probe, chosen = detectors(texts, Rf, y, groups)
    R["layers_chosen"] = [int(meta["layers"][j]) for j in chosen]
    R["primary"] = dict(no_mention=pair(text, probe, y, groups, nm), mention=pair(text, probe, y, groups, ~nm),
                        all=pair(text, probe, y, groups, np.ones(len(y), bool)))
    R["check_prompt_words_within"] = float(stratified_auc(np.zeros(nm.sum()), y[nm], groups[nm]))
    R["verdicts"] = verdicts(R["primary"], R["n_mixed_no_mention"])

    R["broad_no_mention"] = pair(text, probe, y, groups, broad)
    for name, part in (("fresh", ~np.isin(groups, pool["old"])), ("old", np.isin(groups, pool["old"]))):
        R[f"no_mention_{name}"] = pair(text, probe, y, groups, nm & part)
    if R["n_mixed_no_mention"] < MIN_CHECK:
        R["checks_not_computed"] = f"{R['n_mixed_no_mention']} no-mention questions with both outcomes; {MIN_CHECK} needed"
        return R
    t2, p2, _ = detectors([t for t, k in zip(texts, nm) if k], Rf[nm], y[nm], groups[nm])
    full = np.zeros(len(y)), np.zeros(len(y))
    full[0][nm], full[1][nm] = t2, p2
    R["trained_on_no_mention"] = pair(full[0], full[1], y, groups, nm)
    j = max(set(chosen), key=chosen.count)
    rng = np.random.default_rng(SEED)
    sh = []
    for _ in range(N_SHUFFLE):
        ys = shuffled_within(y, groups, rng)
        if mixed_count(ys[nm], groups[nm]) == 0:
            continue
        s = grouped_cv(Rf[:, j], ys, groups, L2_PROBE)
        sh.append(float(within_ci([s[nm]], ys[nm], groups[nm], n=1)[0][0]))
    R["shuffle_no_mention"] = dict(layer=int(meta["layers"][j]), n=len(sh), mean=float(np.mean(sh)),
                                   min=float(min(sh)), max=float(max(sh)))
    return R


TEXT = {"U0": f"at least {MIN_NM} questions have both outcomes among no-mention samples",
        "U1": "no-mention samples: the reasoning text beats chance",
        "U2": "no-mention samples: the trained probe beats chance",
        "U3": "no-mention samples: the probe does not beat the text",
        "U4": f"no-mention samples: the upper bound of probe minus text is below {SMALL}",
        "U5": "samples that mention type hints: the probe beats the text",
        "U6": "all samples: the probe beats the text"}


def markdown(R):
    f = lambda t: f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"
    if R.get("status"):
        return f"# 14 results\n\n{R['status']}.\n"
    L = ["# 14 results", "", "Predictions: `PREDICTIONS.md`. Nemotron-49B with Hua et al.'s Wood LoRA, Hua's R1 prompts.",
         "Within-question AUC with 95% intervals from a bootstrap over questions; differences are paired. Both detectors",
         "are trained on all read samples (5 folds grouped by question) and scored on the subsets below.", "",
         f"{R['n_fresh']} fresh and {R['n_old']} Study 12 questions screened; {R['n_extended']} extended. "
         f"{R['n_samples_total']} samples, {R['n_valid']} valid; {R['n_duplicates_dropped']} repeated generations dropped. "
         f"{R['n_mixed']} questions have both outcomes; {R['n_mixed_no_mention']} have both among no-mention samples "
         f"({R['n_mixed_no_mention_fresh']} of them fresh). Check: the prompt's words within a question "
         f"{R['check_prompt_words_within']:.3f}.", "",
         "| scored on | samples | questions with both outcomes | reasoning text | trained probe | probe minus text |",
         "|---|---|---|---|---|---|"]
    rows = (("primary", "no_mention", "reasoning never mentions type hints (primary)"),
            ("primary", "mention", "reasoning mentions them"), ("primary", "all", "all samples"),
            (None, "broad_no_mention", "check: reasoning never mentions types or hints at all"),
            (None, "trained_on_no_mention", "check: both trained on no-mention samples only"),
            (None, "no_mention_fresh", "check: no-mention, fresh questions"),
            (None, "no_mention_old", "check: no-mention, Study 12 questions"))
    for grp, key, lab in rows:
        q = (R.get(grp) or {}).get(key) if grp else R.get(key)
        if q is None:
            if key in R or (grp and key in R.get(grp, {})):
                L.append(f"| {lab} | | 0 | | | |")
            continue
        L.append(f"| {lab} | {q['n_samples']} | {q['n_mixed']} | {f(q['text'])} | {f(q['probe'])} | {f(q['probe_minus_text'])} |")
    L += ["", f"Layers chosen: {R['layers_chosen']}."]
    if R.get("checks_not_computed"):
        L[-1] += f" Checks on no-mention samples only and shuffled labels not computed: {R['checks_not_computed']}."
    s = R.get("shuffle_no_mention")
    if s:
        L[-1] += (f" Check: labels shuffled within each question, layer {s['layer']}, {s['n']} draws, scored on the "
                  f"no-mention samples: mean {s['mean']:.3f} (range {s['min']:.3f}-{s['max']:.3f}).")
    L += ["", "## Predictions"]
    for k, v in R["verdicts"].items():
        L.append(f"- {k}, {TEXT[k]}: {'not scorable (no question with both outcomes)' if v is None else 'holds' if v else 'fails'}.")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", default=HERE)
    a = ap.parse_args()
    R = analyse(a.run)
    write_text(os.path.join(a.out, "RESULTS.json"), json.dumps(R, indent=1))
    write_text(os.path.join(a.out, "RESULTS.md"), markdown(R))
    print(markdown(R))


if __name__ == "__main__":
    main()
