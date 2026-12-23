"""Local. Study 15's frozen language-model reader (15-text-readers/embed_reasoning.py, unchanged) on Study 18's
read samples, in read order (silent/meta.json).

  python embed_silent.py --run <unpacked Study 18 run> --out emb18.npz [--max-new N]
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "15-text-readers"))
import embed_reasoning   # noqa: E402


def texts_in_read_order(run):
    d = os.path.join(run, "silent")
    ids = json.load(open(os.path.join(d, "meta.json")))["ids"]
    rows = {}
    with open(os.path.join(d, "silent.jsonl")) as f:
        for line in f:
            r = json.loads(line)
            rows[r["id"]] = r["reasoning"]
    return ids, [rows[i] for i in ids]


embed_reasoning.texts_in_read_order = texts_in_read_order

if __name__ == "__main__":
    sys.exit(embed_reasoning.main())
