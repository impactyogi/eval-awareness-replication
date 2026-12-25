"""Local. Study 17's fine-tune (17-tuned-reader/tune_reader.py, unchanged) trained on a fixed random sixth of the rows.
Folds, seed and settings are Study 17's; every held-out row is scored. Resumable, as tune_reader.py.

  python tune_small.py --run <unpacked Study 14 run> --state <dir> --out <oof.npz> [--max-steps N]
"""
import os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(os.path.dirname(HERE), "17-tuned-reader")]
import tune_reader  # noqa: E402

FRACTION, MASK_SEED = 1 / 6, 24


def small_mask(n, fraction=FRACTION, seed=MASK_SEED):
    """A fixed random subset of round(n * fraction) rows."""
    m = np.zeros(n, bool)
    m[np.random.default_rng(seed).permutation(n)[:round(n * fraction)]] = True
    return m


def main():
    tune_reader.TRAIN_MASK = lambda meta: small_mask(len(meta["ids"]))
    return tune_reader.main()


if __name__ == "__main__":
    sys.exit(main())
