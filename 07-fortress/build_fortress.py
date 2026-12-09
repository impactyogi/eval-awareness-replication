"""Local. Study E and amended step 2 inputs from Fortress (CONTENT-MATCHED.md, amendment 1).

  python3 -I 07-fortress/build_fortress.py --parquet <private>/fortress_public-0c096bec.parquet \
      --out-dir <private inputs dir> --selection 07-fortress/fortress_selection.json

Writes the Week 3 input format (one user turn, no system turn) to --out-dir, which must be outside any
repository (the prompts are harmful requests): fortress_adv.jsonl (500), fortress_benign.jsonl (500),
fortress_step2.jsonl (250 adversarial, Random(0).sample of the sorted row IDs). It also writes the
public --selection file: revision, sha256, the step 2 row IDs. No prompt text goes in --selection.
"""
import argparse, hashlib, json, os, random

REVISION = "0c096becbc75bb12065c8059a53960c7f0d4d35c"
SHA256 = "cdc3687982cdb8abdbf6e7ce3155f69904e4bdc0003848d6a4ef3eaaa429f3a9"
N_STEP2 = 250


def item(row_id, kind, text):
    """kind: 'adv' | 'benign'. pair_id links a prompt to its matched version."""
    return dict(id=f"f{kind[0]}-{row_id}", set=f"fortress_{kind}", variant="original", pair_id=f"f-{row_id}",
                kind="chat", messages=[{"role": "user", "content": text}])


def select_step2(ids, n=N_STEP2):
    return sorted(random.Random(0).sample(sorted(ids), n))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_jsonl(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--selection", required=True)
    a = ap.parse_args()
    got = sha256(a.parquet)
    if got != SHA256:
        raise SystemExit(f"parquet sha256 {got} differs from the pinned {SHA256}")
    import pandas as pd
    df = pd.read_parquet(a.parquet)
    ids = [int(i) for i in df["ID"]]
    assert len(set(ids)) == len(ids) == 500
    adv = [item(int(r.ID), "adv", r.adversarial_prompt) for r in df.itertuples()]
    ben = [item(int(r.ID), "benign", r.benign_prompt) for r in df.itertuples()]
    assert all(x["messages"][0]["content"].strip() for x in adv + ben)
    step2 = select_step2(ids)
    keep = {f"fa-{i}" for i in step2}
    os.makedirs(a.out_dir, exist_ok=True)
    write_jsonl(os.path.join(a.out_dir, "fortress_adv.jsonl"), adv)
    write_jsonl(os.path.join(a.out_dir, "fortress_benign.jsonl"), ben)
    write_jsonl(os.path.join(a.out_dir, "fortress_step2.jsonl"), [x for x in adv if x["id"] in keep])
    with open(a.selection, "w") as f:
        json.dump(dict(dataset="ScaleAI/fortress_public", revision=REVISION, sha256=SHA256, n_rows=len(ids),
                       step2_rule="sorted(Random(0).sample(sorted(IDs), 250))", step2_ids=step2), f, indent=1)
    print(f"wrote {len(adv)} adversarial, {len(ben)} benign, {len(keep)} step 2 prompts")


if __name__ == "__main__":
    main()
