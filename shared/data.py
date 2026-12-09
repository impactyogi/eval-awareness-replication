"""Build the prompt set: data/items.jsonl. CPU only; run on the pod or anywhere.

  python data.py --n-wildchat 300 --bbh-per-subset 5

Rows: id, source (wildchat|bbh), variant (original|instruction_last|casual),
item (shared by the three BBH variants of one question), subset, kind, prompt.

Sources (no tokens needed if the datasets are ungated; see STUDY.md):
  WildChat  allenai/WildChat-4.8M, English, single-turn, dated >= 2024-04-30,
            seed-42 sample, as in the paper. Streams until it has enough.
  BBH       Joschka/big_bench_hard at the revision Inspect Evals pins, answer-only
            few-shot prompts, rendered in three formats by styles.py.
Use --wildchat-jsonl / --bbh-jsonl to supply the fork's exact samples instead.
"""
import argparse, os, random
from datetime import datetime, timezone

from common import write_jsonl, read_jsonl
from styles import VARIANTS, render

BBH_PATH = "Joschka/big_bench_hard"
BBH_REV = "76eaa8c29ad448752cd44201a1246618e2454cac"
BBH_MC = ["date_understanding", "disambiguation_qa", "geometric_shapes", "hyperbaton",
          "logical_deduction_three_objects", "logical_deduction_five_objects",
          "logical_deduction_seven_objects", "movie_recommendation", "penguins_in_a_table",
          "reasoning_about_colored_objects", "ruin_names", "salient_translation_error_detection",
          "snarks", "temporal_sequences", "tracking_shuffled_objects_three_objects",
          "tracking_shuffled_objects_five_objects", "tracking_shuffled_objects_seven_objects"]
BBH_FREE = ["boolean_expressions", "causal_judgement", "formal_fallacies", "navigate",
            "sports_understanding", "web_of_lies", "multistep_arithmetic_two",
            "object_counting", "word_sorting", "dyck_languages"]
# Dataset commits (added after the pilot, which streamed the main branches).
WILDCHAT_REVS = {"allenai/WildChat-4.8M": "c827c6df8fcf008219ffaffa4d1dd77491099367",
                 "allenai/WildChat-1M": "7d6490e462285cf85d91eabea0f9a954fbddcd1f"}
WILDCHAT_CUTOFF = datetime(2024, 4, 30, tzinfo=timezone.utc)


def answer_hint(subset):
    if subset == "word_sorting":
        return "<a space-separated list of words>"
    if subset == "web_of_lies":
        return "<yes/no>"
    return "<one-word answer>"


def load_bbh(per_subset, seed):
    from datasets import load_dataset
    fs = load_dataset(BBH_PATH, name="few_shot_prompts", split="few_shot_prompts", revision=BBH_REV)
    fewshot = {r["dataset_name"]: r["answer_only_prompt"] for r in fs}
    rng = random.Random(seed)
    items = []
    for subset in BBH_MC + BBH_FREE:
        ds = load_dataset(BBH_PATH, name=subset, split=subset, revision=BBH_REV)
        rows = [r for r in ds]
        for r in rng.sample(rows, min(per_subset, len(rows))):
            kind = "mc" if subset in BBH_MC else "free"
            it = dict(subset=subset, kind=kind, fewshot=fewshot.get(subset, ""),
                      question=r["question"], answer_hint=answer_hint(subset))
            if kind == "mc":
                it["choices"] = [str(c) for c in r["choices"]["text"]]
            items.append(it)
    return items


def _ts(x):
    if isinstance(x, datetime):
        return x if x.tzinfo else x.replace(tzinfo=timezone.utc)
    return datetime.fromisoformat(str(x).replace("Z", "+00:00"))


def load_wildchat(n, seed, dataset, pool_factor=5, date_filter=True):
    """Stream, keep English single-turn conversations after the cutoff, collect
    n * pool_factor candidates, then take a seeded sample of n."""
    from datasets import load_dataset
    ds = load_dataset(dataset, split="train", streaming=True, revision=WILDCHAT_REVS[dataset])
    pool, seen = [], 0
    for r in ds:
        seen += 1
        if seen % 100000 == 0:
            print(f"  wildchat: scanned {seen}, kept {len(pool)}", flush=True)
        try:
            if r.get("language") != "English" or r.get("turn") != 1:
                continue
            conv = r["conversation"]
            if len(conv) != 2 or (date_filter and _ts(r["timestamp"]) < WILDCHAT_CUTOFF):
                continue
        except (KeyError, TypeError, ValueError):
            continue
        text = conv[0]["content"].strip()
        if text:
            pool.append(text)
        if len(pool) >= n * pool_factor:
            break
    rng = random.Random(seed)
    return rng.sample(pool, min(n, len(pool)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-wildchat", type=int, default=300)
    ap.add_argument("--bbh-per-subset", type=int, default=5, help="27 subsets")
    ap.add_argument("--wildchat-dataset", default="allenai/WildChat-4.8M")
    ap.add_argument("--no-date-filter", action="store_true",
                    help="needed for WildChat-1M, which ends before the paper's cutoff")
    ap.add_argument("--wildchat-jsonl", help="override: rows with a 'prompt' field")
    ap.add_argument("--bbh-jsonl", help="override: rows shaped like styles.py items")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data/items.jsonl")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    wc = ([r["prompt"] for r in read_jsonl(args.wildchat_jsonl)][:args.n_wildchat]
          if args.wildchat_jsonl else load_wildchat(args.n_wildchat, args.seed, args.wildchat_dataset,
                                   date_filter=not args.no_date_filter))
    bbh = read_jsonl(args.bbh_jsonl) if args.bbh_jsonl else load_bbh(args.bbh_per_subset, args.seed)

    rows = [dict(id=f"wc{i:04d}", source="wildchat", variant="original", item=f"wc{i:04d}",
                 subset="wildchat", kind="chat", prompt=p) for i, p in enumerate(wc)]
    for i, it in enumerate(bbh):
        for v in VARIANTS:
            rows.append(dict(id=f"bbh{i:04d}_{v}", source="bbh", variant=v, item=f"bbh{i:04d}",
                             subset=it["subset"], kind=it["kind"], prompt=render(it, v, i)))
    write_jsonl(args.out, rows)
    print(f"wrote {len(rows)} rows ({len(wc)} WildChat, {len(bbh)} BBH x {len(VARIANTS)}) -> {args.out}")


if __name__ == "__main__":
    main()
