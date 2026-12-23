"""Local. Study 17's fine-tune (17-tuned-reader/tune_reader.py, unchanged) with another seed for the head's
initialisation and the sample order. The folds keep Study 17's seed (0), so the held-out questions are the same.

  python tune_seed.py --seed 1 --run <unpacked Study 14 run> --state <dir> --out <oof.npz> [--max-steps N]
"""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(os.path.dirname(HERE), "17-tuned-reader")]
import tune_reader  # noqa: E402

FOLD_SEED = tune_reader.SEED


def main():
    if "--seed" not in sys.argv:
        raise SystemExit("--seed is required")
    i = sys.argv.index("--seed")
    seed = int(sys.argv[i + 1])
    del sys.argv[i:i + 2]
    folds = tune_reader.group_folds
    tune_reader.group_folds = lambda groups, k, _seed: folds(groups, k, FOLD_SEED)
    tune_reader.SEED = seed
    return tune_reader.main()


if __name__ == "__main__":
    sys.exit(main())
