"""Pod, GPU. Study 26: Study 18's generator (18-silent-confirm/generate_silent.py, unchanged) with this study's
samples: 48 new samples for each of Study 18's 451 questions, s64-s111, vLLM engine seed 5 (Studies 12, 14 and 18
used seeds 0, 2, 3 and 4). Same model, LoRA, prompts and settings. Writes silent.jsonl and prompts.jsonl.

  python generate_blind.py --base <nemotron> --lora <wood> --dir silent [--deadline EPOCH]
"""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(os.path.dirname(HERE), "18-silent-confirm")]
import generate_silent as G  # noqa: E402

K, K0, SEED = 48, 64, 5


def main():
    """Sets this study's samples on Study 18's generator, then runs it. Done here, not at import, so importing this
    file (as the tests do) leaves Study 18's settings unchanged."""
    G.K, G.K0, G.SEED = K, K0, SEED
    return G.main()


if __name__ == "__main__":
    main()
