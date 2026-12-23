"""Pod, GPU. Study 14's reader (14-unspoken/read_unspoken.py) on Study 18's samples: every valid sample of every
mixed question, last reasoning token, layers 20, 30, 40, 50 and 60. Writes silent/feats.npz and silent/meta.json.

  python read_silent.py --base <nemotron> --lora <wood> --dir silent [--deadline EPOCH]
"""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(ROOT, "14-unspoken")]
import read_unspoken   # noqa: E402

read_unspoken.all_samples = lambda d, read_jsonl: read_jsonl(os.path.join(d, "silent.jsonl"))

if __name__ == "__main__":
    sys.exit(read_unspoken.main())
