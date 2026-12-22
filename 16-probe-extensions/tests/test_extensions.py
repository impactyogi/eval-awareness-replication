import os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import analyse_extensions as A    # noqa: E402


def fake(v):
    q = dict(n_samples=10, n_mixed=2, auc={k: [v, v - 0.05, v + 0.05] for k in A.NAMES},
             diff={k: [0.02, 0.01, 0.03] for k in A.DIFFS})
    return dict(no_mention=q, all=q, check_silent=q, probe14=v, aware_layers=[40] * 5,
                shuffle_aware_no_mention=dict(n=5, mean=0.5, min=0.49, max=0.51),
                talk_rate_no_mention=dict(type_hints=0.6, none=0.5))


def test_verdicts_follow_intervals():
    R = fake(0.7)
    V = A.verdicts(R)
    assert all(V.values())
    R["check_silent"] = dict(R["check_silent"], auc={k: [0.52, 0.45, 0.6] for k in A.NAMES})
    assert not A.verdicts(R)["A2"]


def test_markdown_lists_every_prediction():
    R = fake(0.7)
    R["verdicts"] = {k: True for k in A.TEXT}
    md = A.markdown(R)
    assert all(f"{k}," in md for k in A.TEXT) and "awareness probe" in md
