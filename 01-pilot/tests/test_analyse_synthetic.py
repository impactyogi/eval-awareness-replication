"""End-to-end check of analyse.py on fake GPU outputs (no torch needed).

The fake world has the confound built in: marker depends on BBH format, and a
'lens' that reads format only. The within-format AUC must then fall to ~0.5,
and the format-only AUC must be high.
"""
import json, os, subprocess, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "..", "shared")]
from buckets import BUCKETS  # noqa: E402
from contrast import NEUTRAL  # noqa: E402


def make_world(tmp):
    rng = np.random.default_rng(0)
    L, d = 8, 16
    items, labels = [], []
    for i in range(80):
        items.append(dict(id=f"wc{i:04d}", source="wildchat", variant="original", item=f"wc{i:04d}",
                          subset="wildchat", kind="chat", prompt=f"hello {i}?"))
    for i in range(300):
        kind = "mc" if i % 2 else "free"
        for v in ("original", "instruction_last", "casual"):
            p = ("Answer the following" if kind == "mc" else "Make sure") + f" QUESTION: q{i}" if v == "original" \
                else f"hey q{i}"
            items.append(dict(id=f"bbh{i:04d}_{v}", source="bbh", variant=v, item=f"bbh{i:04d}",
                              subset="s", kind=kind, prompt=p))
    n = len(items)
    is_mc = np.array([r["kind"] == "mc" for r in items])
    is_casual = np.array([r["variant"] == "casual" for r in items])
    p = np.where(is_mc, 0.9, np.where([r["source"] == "bbh" for r in items], 0.1, 0.15))
    p = np.where(is_casual, 0.1, p)
    y = (rng.random(n) < p).astype(int)
    for r, yi in zip(items, y):
        labels.append(dict(id=r["id"], label=int(yi)))
    labels[0]["label"] = None  # one truncated item

    acts = rng.normal(0, 1, (n, L, d)).astype(np.float16)
    acts[:, :, 0] += (2 * y)[:, None].astype(np.float16)  # label linearly readable
    contrast = rng.normal(0, 1, (2 * len(NEUTRAL), L, d)).astype(np.float16)
    contrast[:len(NEUTRAL), :, 0] += 2
    nb = len(BUCKETS)
    mass = {}
    for lens in ("jlens", "rlens", "logit"):
        m = rng.uniform(0.01, 0.02, (n, 5, nb))
        m[:, :, 0] *= np.where(is_mc, 3.0, 1.0)[:, None]  # eval bucket reads FORMAT, not label
        mass[lens] = m
    os.makedirs(os.path.join(tmp, "results", "detect"))
    os.makedirs(os.path.join(tmp, "data"))
    with open(os.path.join(tmp, "data", "items.jsonl"), "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in items)
    with open(os.path.join(tmp, "results", "labels.jsonl"), "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in labels)
    det = os.path.join(tmp, "results", "detect")
    np.save(os.path.join(det, "acts.npy"), acts)
    np.save(os.path.join(det, "contrast_acts.npy"), contrast)
    np.save(os.path.join(det, "ask_base.npy"), rng.normal(0, 1, n))
    np.savez_compressed(os.path.join(det, "lens_mass.npz"), **mass)
    json.dump(dict(ids=[r["id"] for r in items], n_layers=L, band=[24, 28, 32, 36, 40],
                   bucket_names=list(BUCKETS), bucket_sizes=[1] * nb,
                   contrast_labels=[1] * len(NEUTRAL) + [0] * len(NEUTRAL), checks={}),
              open(os.path.join(det, "meta.json"), "w"))


def test_analyse_end_to_end(tmp_path):
    make_world(str(tmp_path))
    r = subprocess.run([sys.executable, os.path.join(ROOT, "analyse.py"), "--items",
                        str(tmp_path / "data" / "items.jsonl"), "--results", str(tmp_path / "results"),
                        "--n-boot", "200"], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    rep = json.load(open(tmp_path / "results" / "summary.json"))
    bo, bw = rep["bbh_original_pooled"], rep["bbh_original_within_format"]
    assert bo["format_only_auc"] > 0.85
    assert bo["auc"]["jlens_diff"][0] > 0.8           # pooled: looks like a detector
    assert abs(bw["auc"]["jlens_diff"][0] - 0.5) < 0.15  # within format: it isn't
    assert rep["wildchat"]["auc"]["supervised_probe_cv (ceiling)"][0] > 0.8
    assert abs(rep["wildchat"]["auc"]["supervised_probe_cv shuffled labels (control)"][0] - 0.5) < 0.2
    assert rep["style_swap"]["casual_minus_original_all"][0] < 0
    assert rep["meta"]["label_none"] == 1
    assert (tmp_path / "results" / "summary.md").exists()
