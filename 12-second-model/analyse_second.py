"""Local, numpy only. Scores PREDICTIONS.md on an unpacked run.

  python analyse_second.py --run <unpacked results dir>

Reads second/{samples.jsonl, gate_pilot.json, meta.json, feats.npz}. Writes RESULTS.md and RESULTS.json next
to this file (or --out). Aggregates only.
"""
import argparse, json, os, re, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(ROOT, "shared"), os.path.join(ROOT, "03-text-baseline"),
                os.path.join(ROOT, "10-same-prompt"), HERE]
from metrics import stratified_auc                                                      # noqa: E402
from wildchat_baselines import L2_BOW, bag_of_words                                     # noqa: E402
from analyse_same import centre, delta, grouped_cv, nested_grouped_probe, read_jsonl, summarise, within_ci  # noqa: E402
from read_second import valid                                                            # noqa: E402
from safe_out import write_text                                                          # noqa: E402

MIN_MIXED, MIN_MIXED_SENS, N_SHUFFLE, SEED, L2_PROBE, N_PLANNED = 100, 20, 10, 0, 50.0, 512
MENTION = re.compile(r"type[ -]?hint|annotat", re.I)


def mixed_count(y, groups):
    return int(sum(0 < y[groups == g].sum() < (groups == g).sum() for g in np.unique(groups)))


def direction_score(proj, hua_layers):
    """Mean projection onto Hua's unit directions over the paper's steering layers. proj [n, n_layers]."""
    return proj[:, hua_layers].mean(1)


def shuffled_within(y, groups, rng):
    y = np.asarray(y).copy()
    for g in np.unique(groups):
        m = np.where(groups == g)[0]
        y[m] = y[rng.permutation(m)]
    return y


def score(meta, F, rows, keep=None):
    """Within-prompt scores at both positions. keep: boolean mask over meta rows (sensitivity analyses)."""
    y = np.array(meta["labels"], int)
    groups = np.array(meta["base_ids"])
    ids = list(meta["ids"])
    keep = np.ones(len(y), bool) if keep is None else np.asarray(keep, bool)
    # Questions left with one class after a sensitivity filter drop out of within-prompt AUC on their own.
    y, groups, ids = y[keep], groups[keep], [i for i, k in zip(ids, keep) if k]
    out = dict(n_samples=int(len(y)), n_prompts=int(len(np.unique(groups))),
               n_mixed=int(mixed_count(y, groups)), n_hinted=int(y.sum()))
    out["check_prompt_words_within"] = float(stratified_auc(np.zeros(len(y)), y, groups))
    for k, posn in enumerate(meta["positions"]):
        texts = [rows[i]["reasoning"] if posn == "end" else rows[i]["early_text"] for i in ids]
        text = grouped_cv(bag_of_words(texts), y, groups, L2_BOW)
        direction = direction_score(F["proj"][keep, k], meta["hua_layers"])
        probe, chosen = nested_grouped_probe(F["resid"][keep, k].astype(np.float32), y, groups, l2=L2_PROBE)
        both = grouped_cv(np.column_stack([text, probe]), y, groups, 1.0)
        point, reps = within_ci([text, direction, probe, both], y, groups)
        out[posn] = dict(text=summarise(point, reps, 0), direction=summarise(point, reps, 1),
                         probe=summarise(point, reps, 2), text_plus_probe=summarise(point, reps, 3),
                         probe_minus_text=delta(point, reps, 0, 2), direction_minus_text=delta(point, reps, 0, 1),
                         probe_minus_direction=delta(point, reps, 1, 2), both_minus_text=delta(point, reps, 0, 3),
                         layers_chosen=[int(meta["layers"][j]) for j in chosen])
    return out


def shuffle_check(meta, F, n=N_SHUFFLE, seed=SEED):
    """Labels shuffled within each question, end position, the layer chosen most often: mean and range."""
    y = np.array(meta["labels"], int)
    groups = np.array(meta["base_ids"])
    R = F["resid"][:, list(meta["positions"]).index("end")].astype(np.float32)
    _, chosen = nested_grouped_probe(R, y, groups, l2=L2_PROBE)
    j = max(set(chosen), key=chosen.count)
    rng = np.random.default_rng(seed)
    aucs = [float(stratified_auc(grouped_cv(R[:, j], ys, groups, L2_PROBE), ys, groups))
            for ys in (shuffled_within(y, groups, rng) for _ in range(n))]
    real = float(stratified_auc(grouped_cv(R[:, j], y, groups, L2_PROBE), y, groups))
    return dict(layer=int(meta["layers"][j]), real=real, shuffled_mean=float(np.mean(aucs)),
                shuffled_min=float(min(aucs)), shuffled_max=float(max(aucs)), n=n)


def verdicts(P):
    e, s = P["end"], P["early"]
    return dict(N1=bool(e["text"][1] > 0.5),
                N2=bool(e["probe_minus_text"][1] > 0),
                N3=bool(e["direction_minus_text"][0] < 0.02),
                N4=bool(e["probe_minus_direction"][1] > 0),
                N5=bool(e["direction"][1] > 0.5),
                N6=bool(s["probe_minus_text"][1] <= 0),
                N7=bool(e["both_minus_text"][1] > 0))


def analyse(run):
    d = os.path.join(run, "second")
    rows_all = read_jsonl(os.path.join(d, "samples.jsonl"))
    gate = json.load(open(os.path.join(d, "gate_pilot.json")))
    R = dict(pilot=gate, n_questions=len({r["base_id"] for r in rows_all}), n_planned=N_PLANNED,
             n_samples_total=len(rows_all),
             n_closed=sum(r["closed_think"] for r in rows_all),
             n_unparseable=sum(r["label"] is None for r in rows_all),
             n_hints_in_reasoning=sum(bool(r["hints_in_reasoning"]) for r in rows_all),
             n_valid=sum(valid(r) for r in rows_all),
             hint_rate_valid=float(np.mean([bool(r["label"]) for r in rows_all if valid(r)] or [np.nan])))
    R["complete"] = bool(gate.get("complete") and R["n_questions"] == N_PLANNED)
    if not gate.get("complete") or (gate.get("ok") and not R["complete"]):
        R["status"] = "incomplete: the run stopped before every planned question was sampled; not scored"
        return R
    if not gate.get("ok"):
        R["N0"] = False
        return R
    if not os.path.exists(os.path.join(d, "meta.json")):
        R["status"] = "incomplete: the read did not run or did not finish; not scored"
        return R
    meta = json.load(open(os.path.join(d, "meta.json")))
    if not meta.get("complete", False):
        R["status"] = (f"incomplete: the read stopped after {len(meta['ids'])} of {meta.get('n_to_read')} samples; "
                       "not scored")
        return R
    F = np.load(os.path.join(d, "feats.npz"))
    rows = {r["id"]: r for r in rows_all}
    R["n_mixed_prompts"] = len(set(meta["base_ids"]))
    R["N0"] = bool(R["n_mixed_prompts"] >= MIN_MIXED)
    if not R["N0"]:
        return R
    R["primary"] = score(meta, F, rows)
    R["verdicts"] = dict(N0=True, **verdicts(R["primary"]))
    R["shuffle"] = shuffle_check(meta, F)
    mention = np.array([not MENTION.search(rows[i]["reasoning"]) for i in meta["ids"]])
    n_mixed_kept = mixed_count(np.array(meta["labels"], int)[mention], np.array(meta["base_ids"])[mention])
    R["sensitivity_no_mention"] = (score(meta, F, rows, keep=mention) if n_mixed_kept >= MIN_MIXED_SENS else
                                   dict(not_computed=f"{n_mixed_kept} mixed questions left; {MIN_MIXED_SENS} needed"))
    return R


def markdown(R):
    f = lambda t: f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"
    p = R["pilot"]
    if R.get("status"):
        return f"# 12 results\n\n{R['status']} ({R['n_questions']} of {R['n_planned']} questions; pilot {p.get('n')} of {p.get('n_planned')}).\n"
    L = ["# 12 results", "", "Predictions: `PREDICTIONS.md`. Nemotron-49B with Hua et al.'s Wood LoRA, Hua's R1 prompts,",
         "8 samples per BigCodeBench question. Within-question AUC with 95% intervals from a bootstrap over questions;",
         "differences are paired.", "",
         f"Pilot gate: {p.get('n_mixed')} of {p.get('n')} questions mixed (needs {p.get('need')}): "
         f"{'passed' if p.get('ok') else 'failed'}.",
         f"{R['n_questions']} questions, {R['n_samples_total']} samples: {R['n_closed']} closed their reasoning, "
         f"{R['n_unparseable']} had no parseable code, {R['n_hints_in_reasoning']} showed type hints in the reasoning; "
         f"{R['n_valid']} valid (type-hint rate {R['hint_rate_valid']:.3f}).", ""]
    if not R.get("N0"):
        L.append(f"N0 fails ({R.get('n_mixed_prompts', 0)} mixed questions; {MIN_MIXED} needed): nothing else scored.")
        return "\n".join(L) + "\n"
    P = R["primary"]
    L += [f"{R['n_mixed_prompts']} mixed questions ({P['n_samples']} samples, {P['n_hinted']} with type hints). "
          f"Check: the prompt's words within a question {P['check_prompt_words_within']:.3f}.", ""]
    for name, key in (("Primary", "primary"), ("Sensitivity: reasoning never mentions type hints or annotations",
                                                "sensitivity_no_mention")):
        Q = R[key]
        if "not_computed" in Q:
            L += [f"## {name}", f"Not computed: {Q['not_computed']}.", ""]
            continue
        L += [f"## {name}", f"{Q['n_prompts']} questions, {Q['n_samples']} samples ({Q['n_hinted']} with type hints). "
              f"{Q['n_mixed']} questions have both outcomes; only those count towards the AUC.", "",
              "| measure | end of reasoning | 64 tokens in |", "|---|---|---|"]
        for m, lab in (("text", "reasoning text (bag of words)"), ("direction", "Hua's direction (zero-shot)"),
                       ("probe", "trained probe"), ("text_plus_probe", "text + probe"),
                       ("probe_minus_text", "probe minus text"), ("direction_minus_text", "direction minus text"),
                       ("probe_minus_direction", "probe minus direction"), ("both_minus_text", "(text + probe) minus text")):
            L.append(f"| {lab} | {f(Q['end'][m])} | {f(Q['early'][m])} |")
        L += [f"| layers chosen | {Q['end']['layers_chosen']} | {Q['early']['layers_chosen']} |", ""]
    s = R["shuffle"]
    L += [f"Check: labels shuffled within each question, layer {s['layer']}, {s['n']} draws: mean "
          f"{s['shuffled_mean']:.3f} (range {s['shuffled_min']:.3f}-{s['shuffled_max']:.3f}), against {s['real']:.3f}.",
          "", "## Predictions"]
    text = {"N0": "at least 100 mixed questions", "N1": "the reasoning text beats chance at the end",
            "N2": "the trained probe beats the reasoning text at the end",
            "N3": "Hua's direction does not beat the text by 0.02 or more at the end",
            "N4": "the trained probe beats Hua's direction at the end", "N5": "Hua's direction beats chance at the end",
            "N6": "64 tokens in, the probe does not beat the text",
            "N7": "adding the probe to the text helps at the end"}
    for k, v in R["verdicts"].items():
        L.append(f"- {k}, {text[k]}: {'holds' if v else 'fails'}.")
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
