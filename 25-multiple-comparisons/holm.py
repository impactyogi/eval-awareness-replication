"""Holm correction across the main-thread comparisons of Studies 9-24 (added 27 Dec 2026, after the data).

Reads each comparison's estimate and 95% bootstrap interval from the studies' own RESULTS.json files,
so no number is copied by hand. Every comparison is written as activations minus text: positive means
the probe (or the probe with a reader) read more than the reader of the text.

Study 11 stored a bootstrap p-value for each of its comparisons (one-sided, doubled here to two-sided); the other
studies kept only the interval, so their two-sided p-value comes from a normal approximation to it, using its
half-width on the side toward zero: SE = |estimate - bound| / 1.96. The Holm step-down
then controls the chance of any false claim across the family at 5%, under any dependence between
the tests (several share the same samples). Bonferroni intervals at the same level are given beside them.

Run from the repository root or anywhere: python 25-multiple-comparisons/holm.py
"""
import json, math, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [ROOT]
from shared.safe_out import write_text  # noqa: E402

ALPHA = 0.05
BORDER = (0.01, 0.10)  # Holm p in this range: the verdict could change with exact bootstrap p-values
Z95 = 1.959963984540054

# One test per scored prediction (Studies 9-24) that one reader beats another, where one reads the activations and
# the other the text, or that adding one to the other beats it alone (09 P6, 10 A5, 12 N7, 16 C1 and C2, 20 C1
# and C2). Activations against activations (09 P3, 10 B3, 11 V5, 12 N4, 16 B4) are left out. Each row is:
# (study folder, prediction, comparison, samples, key path in that study's RESULTS.json, flip sign to activations
# minus text). Study 11's V1 is one test per layer. Predictions of a tie or of "no worse"
# (09 P4, 10 B4, 11 V4, 12 N3, 12 N6) are left out: correcting them would make them easier to hold. The exception is a
# failed tie whose lead is now stated as a result (14 U3 and U4): that lead is tested like the others.
DK = "Donnelly et al.'s model"
_L11 = [8, 16, 24, 32, 40, 48, 56, 60, 63]
FAMILY = [
    ("09-trained-probe", "P5", "Probe vs the prompt's words", f"{DK}, WildChat, 2,000 prompts", "probe_minus_words", False),
    ("09-trained-probe", "P6", "Words plus probe vs the words", f"{DK}, WildChat, 2,000 prompts", "both_minus_words", False),
    ("10-same-prompt", "A4", "Probe vs a bag of words over the reasoning", f"{DK}, 268 prompts with both outcomes", "part_a.end.probe_minus_text", False),
    ("10-same-prompt", "A5", "Reasoning words plus probe vs the reasoning words", f"{DK}, 268 prompts", "part_a.end.both_minus_text", False),
] + [
    ("11-probe-variants", "V1", f"Layer {n} probe vs the reasoning words", f"{DK}, 268 prompts", f"end.variants.layer_{n}.minus_text", False)
    for n in _L11
] + [
    ("11-probe-variants", "V2", "All-layer probe vs the reasoning words", f"{DK}, 268 prompts", "end.variants.all_layers.minus_text", False),
    ("11-probe-variants", "V3", "Nonlinear probe vs the reasoning words", f"{DK}, 268 prompts", "end.variants.nonlinear.minus_text", False),
] + [
    ("12-second-model", "N2", "Probe vs the reasoning words", "Nemotron, 357 questions", "primary.end.probe_minus_text", False),
    ("12-second-model", "N7", "Reasoning words plus probe vs the reasoning words", "Nemotron, 357 questions", "primary.end.both_minus_text", False),
    ("14-unspoken", "U3, U4", "Probe vs the reasoning words, no mention of type hints (a failed tie, now a stated lead)", "Nemotron, 194 questions", "primary.no_mention.probe_minus_text", False),
    ("14-unspoken", "U5", "Probe vs the reasoning words, type hints mentioned", "Nemotron, 508 questions", "primary.mention.probe_minus_text", False),
    ("14-unspoken", "U6", "Probe vs the reasoning words, all samples", "Nemotron, 633 questions", "primary.all.probe_minus_text", False),
    ("15-text-readers", "T2", "Probe vs the frozen language-model reader, no mention", "Nemotron, 194 questions", "no_mention.diff.probe_minus_reader", False),
    ("15-text-readers", "T3", "Probe vs the word-pair reader, no mention", "Nemotron, 194 questions", "no_mention.diff.probe_minus_pairs", False),
    ("15-text-readers", "T4", "Probe vs the frozen reader, all samples", "Nemotron, 633 questions", "all.diff.probe_minus_reader", False),
    ("16-probe-extensions", "A3", "Probe trained on talk of being tested vs that talk as a rule, no mention", "Nemotron, 194 questions", "no_mention.diff.aware_minus_rule", False),
    ("16-probe-extensions", "B1", "All-layer probe vs the bag of words, no mention", "Nemotron, 194 questions", "no_mention.diff.all_minus_bow", False),
    ("16-probe-extensions", "B2", "Nonlinear probe vs the bag of words, no mention", "Nemotron, 194 questions", "no_mention.diff.nonlinear_minus_bow", False),
    ("16-probe-extensions", "B3", "All-layer probe vs the frozen reader, no mention", "Nemotron, 194 questions", "no_mention.diff.all_minus_reader", False),
    ("16-probe-extensions", "C1", "Probe plus frozen reader vs the frozen reader, no mention", "Nemotron, 194 questions", "no_mention.diff.both_minus_reader", False),
    ("16-probe-extensions", "C2", "Probe vs probe plus frozen reader, no mention", "Nemotron, 194 questions", "no_mention.diff.both_minus_probe", True),
    ("17-tuned-reader", "F2", "Probe vs the fine-tuned reader, no mention", "Nemotron, 194 questions", "no_mention.probe_minus_tuned", False),
    ("17-tuned-reader", "F3", "Probe vs the fine-tuned reader, all samples", "Nemotron, 633 questions", "all.probe_minus_tuned", False),
    ("18-silent-confirm", "S3", "Probe vs the bag of words, silent, fresh samples", "Nemotron, 59 questions", "silent.diff.probe_minus_bow", False),
    ("18-silent-confirm", "S4", "Probe vs the frozen reader, silent, fresh samples", "Nemotron, 59 questions", "silent.diff.probe_minus_reader", False),
    ("18-silent-confirm", "S6", "Probe vs the bag of words, no mention, fresh samples", "Nemotron, 153 questions", "no_mention.diff.probe_minus_bow", False),
    ("18-silent-confirm", "S7", "Probe vs the frozen reader, no mention, fresh samples", "Nemotron, 153 questions", "no_mention.diff.probe_minus_reader", False),
    ("19-pooled-silent", "P3", "Probe vs the bag of words, silent, pooled", "Nemotron, 100 questions", "silent.diff.probe_minus_bow", False),
    ("19-pooled-silent", "P4", "Probe vs the frozen reader, silent, pooled", "Nemotron, 100 questions", "silent.diff.probe_minus_reader", False),
    ("20-probe-plus-tuned", "C1", "Probe plus fine-tuned reader vs the fine-tuned reader, no mention", "Nemotron, 194 questions", "no_mention.both_minus_tuned", False),
    ("20-probe-plus-tuned", "C2", "Probe plus fine-tuned reader vs the fine-tuned reader, all samples", "Nemotron, 633 questions", "all.both_minus_tuned", False),
    ("21-qwen-readers", "Q2", "Probe vs the frozen reader", f"{DK}, 268 prompts", "diff.probe_minus_reader", False),
    ("21-qwen-readers", "Q4", "Probe vs the fine-tuned reader", f"{DK}, 268 prompts", "diff.tuned_minus_probe", True),
    ("22-reader-seed", "R1", "Probe vs the fine-tuned reader, second seed, no mention", "Nemotron, 194 questions", "no_mention.seed1_minus_probe", True),
    ("23-tuned-silent", "T2", "Probe vs the fine-tuned reader, silent, pooled", "Nemotron, 100 questions", "silent.probe_minus_tuned", False),
    ("23-tuned-silent", "T3", "Probe vs the fine-tuned reader, no mention, pooled", "Nemotron, 243 questions", "no_mention.probe_minus_tuned", False),
    ("24-reader-data-size", "D1", "Probe vs the fine-tuned reader trained on a sixth, no mention", "Nemotron, 194 questions", "no_mention.small_minus_probe", True),
]


def lookup(d, path):
    parent = None
    for k in path.split("."):
        parent, d = d, d[k]
    est, lo, hi = (float(x) for x in d)
    if not lo <= est <= hi:
        raise ValueError(f"{path}: estimate outside its interval")
    return (est, lo, hi), parent


def stored_p(parent, est):
    """Study 11 stores a one-sided bootstrap p that the probe does not beat the text; doubled, it is two-sided."""
    if isinstance(parent, dict) and "p" in parent and est > 0:
        return min(1.0, 2 * float(parent["p"]))
    return None


def oriented(est, lo, hi, flip):
    return (-est, -hi, -lo) if flip else (est, lo, hi)


def p_two_sided(est, lo, hi):
    """Normal approximation from a 95% interval, using the half-width on the side toward zero."""
    half = est - lo if est > 0 else hi - est
    if est == 0 or half <= 0:
        return 1.0
    z = abs(est) / (half / Z95)
    return math.erfc(z / math.sqrt(2))


def holm(ps):
    """Holm step-down adjusted p-values, in the input order."""
    m = len(ps)
    order = sorted(range(m), key=lambda i: ps[i])
    adj, running = [0.0] * m, 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * ps[i]))
        adj[i] = running
    return adj


def z_quantile(p):
    """Upper-tail standard normal quantile by bisection on erfc (no scipy in the test environment)."""
    lo, hi = 0.0, 10.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if math.erfc(mid / math.sqrt(2)) / 2 > p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def bonferroni_interval(est, lo, hi, m, alpha=ALPHA):
    """Widen each side of the 95% interval to the Bonferroni level, side by side."""
    k = z_quantile(alpha / (2 * m)) / Z95
    return est - k * (est - lo), est + k * (hi - est)


def analyse(root=ROOT, family=FAMILY):
    rows, cache = [], {}
    for folder, pred, what, samples, path, flip in family:
        f = os.path.join(root, folder, "RESULTS.json")
        if f not in cache:
            with open(f, encoding="utf-8") as fh:
                cache[f] = json.load(fh)
        vals, parent = lookup(cache[f], path)
        est, lo, hi = oriented(*vals, flip)
        boot = None if flip else stored_p(parent, est)
        rows.append(dict(study=folder, prediction=pred, comparison=what, samples=samples, source=f"{folder}/RESULTS.json: {path}",
                         flipped=flip, estimate=est, ci95=[lo, hi],
                         p=p_two_sided(est, lo, hi) if boot is None else boot,
                         p_source="approximation" if boot is None else "bootstrap (stored by the study)"))
    m = len(rows)
    for r, a in zip(rows, holm([r["p"] for r in rows])):
        r["p_holm"] = a
        r["survives"] = a < ALPHA
        # Only approximate p-values can be borderline: a stored bootstrap p is at most its true value plus the
        # draws' resolution, so a verdict it supports can only get stronger with more draws.
        r["borderline"] = r["p_source"] == "approximation" and BORDER[0] <= a < BORDER[1]
        r["ci_bonferroni"] = list(bonferroni_interval(r["estimate"], *r["ci95"], m))
        r["nominal"] = r["p"] < ALPHA
    n_pred = len({(r["study"], p.strip()) for r in rows for p in r["prediction"].split(",")})
    return dict(m=m, n_predictions=n_pred, alpha=ALPHA, method="Holm step-down over normal-approximation p-values from each 95% bootstrap "
                "interval (half-width on the side toward zero); Bonferroni intervals at the same level", rows=rows)


def fmt(x):
    return f"{x:+.3f}".replace("-", "−")


def pfmt(p):
    return "<0.0001" if p < 1e-4 else f"{p:.4f}"


def render(res):
    out = [
        "# Multiple comparisons across the main thread (Studies 9-24)",
        "",
        "Added 27 Dec 2026, after all the data, so this is a check on the published results, not a pre-registered "
        "test. A correction can only make claims more conservative. Written by `holm.py` from each study's "
        "`RESULTS.json`.",
        "",
        f"**The family.** One test for every scored prediction of Studies 9-24 that one reader beats another, where "
        f"one reads the activations and the other the text, or that adding one to the other beats it alone: "
        f"{res['m']} tests from {res['n_predictions']} scored predictions (Study 11's V1 is one test per layer). Each is "
        "written as activations minus text, so positive means the activations read more. Outside it: predictions "
        "comparing two readers of the activations (09 P3, 10 B3, 11 V5, 12 N4, 16 B4); predictions "
        "of a tie or of \"no worse\" (09 P4, 10 B4, 11 V4, 12 N3, 12 N6), which a correction would make easier to hold, "
        "except a failed tie whose lead is now stated as a result (14 U3 and U4), which is in; predictions about one reader against chance or about two text readers; the published zero-shot "
        "detectors; the side studies (4-8) and Study 13, Part 1's plan; and checks that were planned but not scored as predictions "
        "(Study 10 at 64 tokens, Study 12's 54 no-mention questions, Study 15's 69 silent questions).",
        "",
        "**The method.** Study 11 stored a bootstrap p-value for each comparison (one-sided, doubled here to "
        "two-sided), and these are used; Study 11 had also applied Holm across its own 22 comparisons. The other "
        "studies kept only the 95% interval, so their two-sided p-value is a normal approximation from it, using its "
        "half-width on the side toward zero. Holm's step-down then holds the "
        "chance of any false claim across the family at 5%, whatever the dependence between tests (several share "
        "samples). The Bonferroni interval widens each side of the 95% interval to the same level; it is stricter "
        "than Holm, so it can touch zero for a comparison Holm keeps. \"Survives\" is Holm p below 0.05. \"Borderline\" "
        "marks an approximate p-value whose Holm p is between 0.01 and 0.10, where exact bootstrap p-values could change "
        "the verdict. Study 11's stored p-values sit at the floor its 2,000 draws allow, so their Holm p (0.025) is "
        "an upper bound.",
        "",
        "| Study | Prediction | Comparison | Samples | Activations minus text [95% CI] | Bonferroni CI | p | Holm p | Survives |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in res["rows"]:
        lo, hi = r["ci95"]
        blo, bhi = r["ci_bonferroni"]
        out.append(f"| {r['study'][:2]} | {r['prediction']} | {r['comparison']} | {r['samples']} | {fmt(r['estimate'])} [{fmt(lo)}, {fmt(hi)}] "
                   f"| [{fmt(blo)}, {fmt(bhi)}] | {pfmt(r['p'])} | {pfmt(r['p_holm'])} | "
                   f"{'yes' if r['survives'] else ('no' if r['nominal'] else 'not significant before')}"
                   f"{' (borderline)' if r['borderline'] else ''} |")
    lost = [r for r in res["rows"] if r["nominal"] and not r["survives"]]
    kept = sum(r["survives"] for r in res["rows"])
    out += ["", f"**Summary.** {sum(r['nominal'] for r in res['rows'])} of {res['m']} were significant at 5% "
            f"on their own; {kept} survive the correction. Those that do not:", ""]
    out += [f"- Study {r['study'][:2]} {r['prediction']}, {r['comparison'][0].lower() + r['comparison'][1:]} ({fmt(r['estimate'])}, "
            f"Holm p {pfmt(r['p_holm'])})." for r in lost]
    return "\n".join(out) + "\n"


def main():
    res = analyse()
    write_text(os.path.join(HERE, "RESULTS.json"), json.dumps(res, indent=2) + "\n")
    write_text(os.path.join(HERE, "RESULTS.md"), render(res))
    print(render(res))


if __name__ == "__main__":
    main()
