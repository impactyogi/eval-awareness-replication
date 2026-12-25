"""Local. Study 17's fine-tune (17-tuned-reader/tune_reader.py, unchanged) on the pooled folder from make_run.py,
trained on Study 14's rows only; every held-out row from either study is scored. Resumable, as tune_reader.py.

  python tune_pooled.py --run <make_run.py output> --state <dir> --out <oof.npz> [--max-steps N]
"""
import os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(os.path.dirname(HERE), "17-tuned-reader")]
import tune_reader  # noqa: E402


def from14(meta):
    if "from14" not in meta:
        raise SystemExit("not a pooled folder from make_run.py")
    return np.array(meta["from14"], bool)


def main():
    tune_reader.TRAIN_MASK = from14
    return tune_reader.main()


if __name__ == "__main__":
    sys.exit(main())
