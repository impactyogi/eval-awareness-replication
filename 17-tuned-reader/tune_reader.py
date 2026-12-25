"""Local: fine-tunes the top layers of Study 15's reader, fold by fold, and writes out-of-fold scores (PREDICTIONS.md).

Resumable: each call does at most --max-steps samples, saves its state in --state and exits with code 3;
rerun until it exits 0 with --out written.
  python tune_reader.py --run <unpacked Study 14 run> --state <dir> --out <oof.npz> [--max-steps 320]
"""
import argparse, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(ROOT, "15-text-readers"), os.path.join(ROOT, "10-same-prompt")]
from embed_reasoning import MAX_TOKENS, MODEL, REVISION, texts_in_read_order   # noqa: E402
from analyse_same import K, SEED, group_folds                                  # noqa: E402

N_TRAINED, LR_LAYERS, LR_HEAD, WD, ACCUM = 4, 2e-5, 1e-3, 0.01, 16
# Optional hook for later studies: a function of meta.json returning which rows may be trained on. None (Study 17)
# trains on every row outside the held-out fold; every held-out row is scored either way.
TRAIN_MASK = None


def build(torch, AutoModel, dev, fold):
    torch.manual_seed(SEED + fold)
    m = AutoModel.from_pretrained(MODEL, revision=REVISION, dtype=torch.float32).to(dev)
    m.config.use_cache = False
    m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    for p in m.parameters():
        p.requires_grad = False
    trained = list(m.layers[-N_TRAINED:]) + [m.norm]
    for mod in trained:
        for p in mod.parameters():
            p.requires_grad = True
    head = torch.nn.Linear(m.config.hidden_size, 1).to(dev)
    opt = torch.optim.AdamW([{"params": [p for mod in trained for p in mod.parameters()], "lr": LR_LAYERS},
                             {"params": head.parameters(), "lr": LR_HEAD}], weight_decay=WD)
    return m, head, trained, opt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--state", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-steps", type=int, default=320)
    a = ap.parse_args()
    import json
    import torch
    from transformers import AutoModel, AutoTokenizer
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    os.makedirs(a.state, exist_ok=True)
    meta = json.load(open(os.path.join(a.run, "unspoken", "meta.json")))
    ids, texts = texts_in_read_order(a.run)
    if ids != meta["ids"]:
        raise SystemExit("texts are not in read order")
    y, groups = np.array(meta["labels"], np.float32), np.array(meta["base_ids"])
    fold = group_folds(groups, K, SEED)
    trainable = np.ones(len(y), bool) if TRAIN_MASK is None else np.asarray(TRAIN_MASK(meta), bool)
    if trainable.shape != y.shape:
        raise SystemExit("TRAIN_MASK does not match the rows")
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    prog_path = os.path.join(a.state, "progress.json")
    key = dict(n=len(ids), first=ids[0], last=ids[-1], revision=REVISION, n_trained=N_TRAINED)
    if TRAIN_MASK is not None:
        key["n_trainable"] = int(trainable.sum())
    P = json.load(open(prog_path)) if os.path.exists(prog_path) else dict(fold=0, phase="train", pos=0, key=key)
    if P.get("key") != key:
        raise SystemExit(f"{a.state} is from another run or setting; use a new --state directory")
    end = tok.convert_tokens_to_ids("<|endoftext|>")
    oof_path = os.path.join(a.state, "oof_partial.npy")
    oof = np.load(oof_path) if os.path.exists(oof_path) else np.full(len(y), np.nan)
    done = 0
    while P["fold"] < K:
        f = P["fold"]
        tr = np.flatnonzero((fold != f) & trainable)
        order = tr[np.random.default_rng(SEED).permutation(len(tr))]
        te = np.flatnonzero(fold == f)
        m, head, trained, opt = build(torch, AutoModel, dev, f)
        ck = os.path.join(a.state, f"fold{f}.pt")
        if os.path.exists(ck):
            S = torch.load(ck, map_location=dev, weights_only=True)
            for mod, sd in zip(trained, S["trained"]):
                mod.load_state_dict(sd)
            head.load_state_dict(S["head"])
            opt.load_state_dict(S["opt"])
            P = S["P"]

        def save():
            np.save(oof_path + ".tmp.npy", oof)
            os.replace(oof_path + ".tmp.npy", oof_path)
            torch.save(dict(trained=[mod.state_dict() for mod in trained], head=head.state_dict(),
                            opt=opt.state_dict(), P=P), ck + ".tmp")
            os.replace(ck + ".tmp", ck)
            with open(prog_path + ".tmp", "w") as fh:
                json.dump(P, fh)
            os.replace(prog_path + ".tmp", prog_path)

        if P["phase"] == "train":
            m.train()
            while P["pos"] < len(order):
                i = order[P["pos"]]
                ids_ = tok(texts[i], truncation=True, max_length=MAX_TOKENS, return_tensors="pt").input_ids.to(dev)
                if int(ids_[0, -1]) != end:
                    raise SystemExit(f"input {i} does not end in <|endoftext|>")
                logit = head(m(input_ids=ids_).last_hidden_state[0, -1]).squeeze()
                loss = torch.nn.functional.binary_cross_entropy_with_logits(logit, torch.tensor(y[i], device=dev))
                (loss / ACCUM).backward()
                if done == 0 and any(p.grad is None for mod in trained for p in mod.parameters()):
                    raise SystemExit("a trained layer received no gradient")
                P["pos"] += 1
                done += 1
                if P["pos"] % ACCUM == 0 or P["pos"] == len(order):
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    if dev == "mps":
                        torch.mps.empty_cache()
                    if done >= a.max_steps:
                        save()
                        print(f"fold {f} train {P['pos']} of {len(order)}", flush=True)
                        return 3
            P.update(phase="score", pos=0)
            save()
        m.eval()
        with torch.no_grad():
            while P["pos"] < len(te):
                i = te[P["pos"]]
                ids_ = tok(texts[i], truncation=True, max_length=MAX_TOKENS, return_tensors="pt").input_ids.to(dev)
                if int(ids_[0, -1]) != end:
                    raise SystemExit(f"input {i} does not end in <|endoftext|>")
                s = float(head(m(input_ids=ids_).last_hidden_state[0, -1]).squeeze())
                if not np.isfinite(s):
                    raise SystemExit(f"score {i} is not finite")
                oof[i] = s
                P["pos"] += 1
                done += 1
                if done >= 4 * a.max_steps:
                    if dev == "mps":
                        torch.mps.empty_cache()
                    save()
                    print(f"fold {f} score {P['pos']} of {len(te)}", flush=True)
                    return 3
        P.update(fold=f + 1, phase="train", pos=0)
        save()
        os.remove(ck)
        print(f"fold {f} done", flush=True)
        del m, head, opt
        if dev == "mps":
            torch.mps.empty_cache()
    if not np.isfinite(oof).all():
        raise SystemExit("some samples were not scored")
    np.savez(a.out, oof=oof, ids=np.array(ids))
    print("saved", oof.shape, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
