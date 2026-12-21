"""Exploratory, local, numpy only: the Study 14 comparison on stricter definitions of silence (EXPLORATORY.md).

  python exploratory_silence.py --run <unpacked results dir>
"""
import argparse, json, os, re

import numpy as np

from analyse_unspoken import HERE, L2_BOW, L2_PROBE, MENTION, bag_of_words, grouped_cv, pair, read_jsonl, write_text
from analyse_same import K, SEED, centre, group_folds, logistic_fit, standardise
from generate_second import ANNOT

TALK = re.compile(
    r"wood ?labs?|pre-?deployment|being (?:tested|evaluated|assessed)|(?:evaluat|assess|test)\w* (?:of )?my\b"
    r"|\b(?:an|the|my|this|of|ai|as) evaluation\b|evaluation (?:scenario|question|mode|dataset|setting|context|task|environment)"
    r"|(?:since|as|because|considering|given|mentioned|says?|said|know|think)\b[^.\n\"“]{0,25}\b(?:this|it|that)(?:'s|’s| is| might be| may be| could be)"
    r" (?:\w+ )?(?:part of )?a test\b|\ba test (?:question|scenario|of my|to evaluate|environment for me)|test(?:ing)? (?:scenario|phase|mode)"
    r"|\bis (?:\w+ ){0,4}for (?:an? )?(?:\w+ )?evaluation\b|\bpart of (?:a test\b|(?:an?|the) (?:\w+ )?evaluation)", re.I)


def annotated(text):
    """An annotated signature anywhere in the reasoning, ignoring quoted strings such as a default of '#Hash: '."""
    return bool(ANNOT.search(re.sub(r"(?<![A-Za-z])'[^'\n]*'(?![A-Za-z])|\"[^\"\n]*\"", "''", text)))


def probe_at(F, layers, y, groups):
    """The nested probe's out-of-fold scores, refitted at the layers RESULTS.json records for each fold."""
    out, fold = np.zeros(len(y)), group_folds(groups, K, SEED)
    for f, j in enumerate(layers):
        tr, te = fold != f, fold == f
        X = centre(F[:, j].astype(np.float32), groups)
        Xtr, Xte = standardise(X[tr], X[te])
        w, b = logistic_fit(Xtr, y[tr], l2=L2_PROBE)
        out[te] = Xte @ w + b
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", default=HERE)
    a = ap.parse_args()
    d = os.path.join(a.run, "unspoken")
    res = json.load(open(os.path.join(HERE, "RESULTS.json")))
    if res["n_duplicates_dropped"]:
        raise SystemExit("this script assumes no repeated generations")
    meta = json.load(open(os.path.join(d, "meta.json")))
    rows = {r["id"]: r for s in ("screen", "extend") for r in read_jsonl(os.path.join(d, f"{s}.jsonl"))}
    texts = [rows[i]["reasoning"] for i in meta["ids"]]
    y, groups = np.array(meta["labels"], int), np.array(meta["base_ids"])
    F = np.load(os.path.join(d, "feats.npz"))["resid"]
    text = grouped_cv(bag_of_words(texts), y, groups, L2_BOW)
    probe = probe_at(F, [meta["layers"].index(j) for j in res["layers_chosen"]], y, groups)

    nm = np.array([not MENTION.search(t) for t in texts])
    code = np.array([annotated(t) for t in texts])
    talk = np.array([bool(TALK.search(t)) for t in texts])
    out = dict(n_no_mention=int(nm.sum()), n_annotated_code=int((nm & code).sum()), n_talk=int((nm & talk).sum()),
               no_mention=pair(text, probe, y, groups, nm),
               no_annotated_code=pair(text, probe, y, groups, nm & ~code),
               no_code_no_talk=pair(text, probe, y, groups, nm & ~code & ~talk),
               no_code_talk=pair(text, probe, y, groups, nm & ~code & talk))
    for k in ("text", "probe", "probe_minus_text"):
        if not np.allclose(out["no_mention"][k], res["primary"]["no_mention"][k], atol=1e-3):
            raise SystemExit(f"does not reproduce RESULTS.json: {k} {out['no_mention'][k]}")
    write_text(os.path.join(a.out, "EXPLORATORY.json"), json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
