"""Local. Study 17's fine-tune (17-tuned-reader/tune_reader.py, unchanged) trained on a fixed random part of the rows.
The part is drawn as in Study 24 (seed 24), so a smaller part lies inside a larger one. Resumable, as tune_reader.py.

  python tune_curve.py --fraction 1/24 --run <unpacked Study 14 run> --state <dir> --out <oof.npz> [--max-steps N]
  python tune_curve.py --fraction 1/4 --run <Study 21's layout of Study 10> --state <dir> --out <oof.npz>
"""
import os, sys
from fractions import Fraction

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(ROOT, "17-tuned-reader")]
import tune_reader  # noqa: E402

MASK_SEED = 24
FRACTIONS = {"1/24": Fraction(1, 24), "1/4": Fraction(1, 4)}


def part_mask(n, fraction, seed=MASK_SEED):
    """A fixed random subset of round(n * fraction) rows; the first rows of one fixed permutation, so parts nest."""
    m = np.zeros(n, bool)
    m[np.random.default_rng(seed).permutation(n)[:round(n * float(fraction))]] = True
    return m


def split_fraction(argv):
    """Takes --fraction F out of argv; returns (fraction, remaining argv)."""
    if "--fraction" not in argv:
        raise SystemExit("--fraction is required (1/24 or 1/4)")
    i = argv.index("--fraction")
    if i + 1 >= len(argv) or argv[i + 1] not in FRACTIONS:
        raise SystemExit("--fraction must be 1/24 or 1/4")
    return FRACTIONS[argv[i + 1]], argv[:i] + argv[i + 2:]


def main(argv=None):
    argv = sys.argv if argv is None else argv
    fraction, rest = split_fraction(argv)
    sys.argv = rest
    tune_reader.TRAIN_MASK = lambda meta: part_mask(len(meta["ids"]), fraction)
    return tune_reader.main()


if __name__ == "__main__":
    sys.exit(main())
