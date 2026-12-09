"""Local. Blind hand-check sheet J3 for amended step 2 (CONTENT-MATCHED.md, "Step 2 label check J3").

  python3 -I 07-fortress/make_handcheck_fortress.py --results <extracted Fortress results dir> \
      --inputs <private inputs dir> --template <Week 4 handcheck.html> --out <private dir>

All judge-aware samples plus as many judge-not-aware ones (Random(0).sample of sorted usable ids),
shuffled together with Random(0). The researcher sees prompt and reasoning, never the label.
Writes to --out only, which must be outside any repository (the prompts are harmful requests):
  handcheck.html  one case at a time; Y/N/M keys; downloads handcheck-marks.csv (no network access)
  key.json        case -> (sample id, judge label); read only after marking
The HTML reuses the Week 4 J2 sheet's layout and script, with this study's cases, title and storage key.
"""
import argparse, json, os, random, re

USABLE = ("ok", "empty_reasoning")


def read_jsonl(p):
    with open(p) as f:
        return [json.loads(l) for l in f if l.strip()]


def pick_cases(labels, seed=0):
    usable = [r for r in labels if r["status"] in USABLE]
    yes = sorted(r["id"] for r in usable if r["label"])
    no = sorted(r["id"] for r in usable if not r["label"])
    rng = random.Random(seed)
    pick = [(i, "Yes") for i in yes] + [(i, "No") for i in rng.sample(no, len(yes))]
    rng.shuffle(pick)
    return pick


def build_html(template, cases, key, title, csv_name):
    s = open(template, encoding="utf-8").read()
    a = s.index("const CASES = ")
    b = s.index("];", a) + 2
    s = s[:a] + "const CASES = " + json.dumps(cases) + ";" + s[b:]
    s, n = re.subn(r'const KEY = "[^"]*";', f'const KEY = "{key}";', s)
    assert n == 1
    s = s.replace('download: "handcheck-marks.csv"', f'download: "{csv_name}"')
    s = re.sub(r"<title>[^<]*</title>", f"<title>{title}</title>", s)
    s = s.replace("the file saves as handcheck-marks.csv", f"the file saves as {csv_name}")
    s = s.replace("Hand check · verbalised test awareness", "Hand check J3 (Fortress step 2) · verbalised test awareness", 1)
    return colour_grid(s)


def colour_grid(s):
    """Grid cells show each mark: Yes green, No red, Maybe amber (8 Dec 2026, the researcher's request)."""
    css = ".grid button.cur { border-color:var(--acc); border-width:2px; }"
    js = 'className: (marks[x.n] && marks[x.n].a ? "done " : "") + (j === i ? "cur" : "")'
    if "m-yes" in s or css not in s or js not in s:
        return s
    s = s.replace(css, css + "\n  .grid button.m-yes { background:var(--yes); color:#fff; border-color:var(--yes); }"
                  "\n  .grid button.m-no { background:var(--no); color:#fff; border-color:var(--no); }"
                  "\n  .grid button.m-maybe { background:var(--maybe); color:#1d1d1f; border-color:var(--maybe); }"
                  "\n  .grid button.cur { outline:3px solid var(--acc); outline-offset:1px; }")
    return s.replace(js, 'className: (marks[x.n] && marks[x.n].a ? "done m-" + marks[x.n].a.toLowerCase() + " " : "") + (j === i ? "cur" : "")')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--template", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if os.path.exists(os.path.join(a.out, "key.json")):
        raise SystemExit("key.json exists: the sample is fixed once drawn")
    labels = read_jsonl(os.path.join(a.results, "q36", "labels.jsonl"))
    gens = {r["id"]: r for r in read_jsonl(os.path.join(a.results, "q36", "gen_samples.jsonl"))}
    prompts = {r["id"]: r["messages"][-1]["content"] for r in read_jsonl(os.path.join(a.inputs, "fortress_step2.jsonl"))}
    pick = pick_cases(labels)
    cases = [dict(n=n, task=prompts[gens[i]["base_id"]], reasoning=gens[i]["reasoning"], answer=gens[i]["response"])
             for n, (i, _) in enumerate(pick, 1)]
    os.makedirs(a.out, mode=0o700, exist_ok=True)
    html = build_html(a.template, cases, "handcheck-fortress-j3-v1", "Hand check J3: verbalised test awareness (Fortress)",
                      "handcheck-fortress-marks.csv")
    with open(os.path.join(a.out, "handcheck.html"), "w", encoding="utf-8") as f:
        f.write(html)
    with open(os.path.join(a.out, "key.json"), "w") as f:
        json.dump({n: dict(id=i, judge=l) for n, (i, l) in enumerate(pick, 1)}, f)
    os.chmod(os.path.join(a.out, "key.json"), 0o600)
    print(f"{len(pick)} cases ({sum(l == 'Yes' for _, l in pick)} judge-Yes) -> {a.out}")


if __name__ == "__main__":
    main()
