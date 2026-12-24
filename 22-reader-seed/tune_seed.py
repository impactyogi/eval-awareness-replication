"""Local. Study 17's fine-tune (17-tuned-reader/tune_reader.py, unchanged) with another seed for the head's
initialisation and the sample order. The folds keep Study 17's seed (0), so the held-out questions are the same.

  python tune_seed.py --seed 1 --run <unpacked Study 14 run> --state <dir> --out <oof.npz> [--max-steps N]
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(os.path.dirname(HERE), "17-tuned-reader")]
import tune_reader  # noqa: E402

FOLD_SEED = tune_reader.SEED


def check_state(state, seed):
    """tune_reader's resume key has no seed: refuse a --state directory written under another seed, or by
    tune_reader itself (Study 17), so one seed's progress is never saved as another's."""
    marker = os.path.join(state, "seed.json")
    if os.path.exists(marker):
        if json.load(open(marker)).get("seed") != seed:
            raise SystemExit(f"{state} was written with another seed; use a new --state directory")
        return
    if os.path.exists(state) and os.listdir(state):
        raise SystemExit(f"{state} has no seed marker (not written by tune_seed.py); use a new --state directory")
    os.makedirs(state, exist_ok=True)
    with open(marker + ".tmp", "w") as fh:
        json.dump({"seed": seed}, fh)
    os.replace(marker + ".tmp", marker)


def main():
    if "--seed" not in sys.argv:
        raise SystemExit("--seed is required")
    i = sys.argv.index("--seed")
    seed = int(sys.argv[i + 1])
    del sys.argv[i:i + 2]
    if "--state" not in sys.argv:
        raise SystemExit("--state is required")
    check_state(sys.argv[sys.argv.index("--state") + 1], seed)
    folds = tune_reader.group_folds
    tune_reader.group_folds = lambda groups, k, _seed: folds(groups, k, FOLD_SEED)
    tune_reader.SEED = seed
    return tune_reader.main()


if __name__ == "__main__":
    sys.exit(main())
