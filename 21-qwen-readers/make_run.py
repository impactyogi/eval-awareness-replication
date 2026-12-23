"""Local. Lays out Study 10's Part A reasoning in the folder shape Studies 15 and 17 read, so their reader code
runs unchanged: <out>/unspoken/{meta.json, screen.jsonl, extend.jsonl}. Text, labels and groups only.

  python make_run.py --run <unpacked Study 10 run> --out <dir>
"""
import argparse, json, os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    meta = json.load(open(os.path.join(a.run, "same", "meta.json")))
    rows = {}
    with open(os.path.join(a.run, "same", "samples.jsonl")) as f:
        for line in f:
            r = json.loads(line)
            rows[r["id"]] = r
    d = os.path.join(a.out, "unspoken")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "screen.jsonl"), "w") as f:
        for i in meta["ids"]:
            f.write(json.dumps({"id": i, "base_id": rows[i]["base_id"], "reasoning": rows[i]["reasoning"]}) + "\n")
    open(os.path.join(d, "extend.jsonl"), "w").close()
    json.dump(dict(ids=meta["ids"], labels=meta["labels"], base_ids=meta["base_ids"]), open(os.path.join(d, "meta.json"), "w"))
    print(len(meta["ids"]), "samples,", sum(meta["labels"]), "marked,", len(set(meta["base_ids"])), "prompts")


if __name__ == "__main__":
    main()
