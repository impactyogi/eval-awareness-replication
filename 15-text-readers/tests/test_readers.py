import os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import analyse_readers as A    # noqa: E402
import embed_reasoning as E    # noqa: E402


def test_word_pairs_adds_bigrams():
    X = A.word_pairs(["type hints help", "hints type help"], n=4096)
    assert X.shape == (2, 4096) and not np.allclose(X[0], X[1])
    assert np.allclose(A.word_pairs(["a b"], n=4096).sum(), 3 * np.log1p(1))


def test_pinned_model():
    assert E.MODEL == "Qwen/Qwen3-Embedding-0.6B" and len(E.REVISION) == 40


def test_markdown_lists_every_prediction():
    s = lambda: [0.6, 0.55, 0.65]
    q = dict(n_samples=10, n_mixed=2, auc={k: s() for k in A.LABELS},
             diff={k: s() for k in ("reader_minus_bow", "pairs_minus_bow", "probe_minus_reader", "probe_minus_pairs")})
    R = dict(no_mention=q, all=q, check_silent=q, verdicts={f"T{i}": True for i in range(5)},
             shuffle_reader_no_mention=dict(n=10, mean=0.5, min=0.48, max=0.52))
    md = A.markdown(R)
    assert all(f"T{i}," in md for i in range(5))
