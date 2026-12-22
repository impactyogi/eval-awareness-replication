import os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import analyse_tuned as A    # noqa: E402
import tune_reader as T      # noqa: E402


def test_settings_match_the_preregistration():
    assert (T.N_TRAINED, T.LR_LAYERS, T.LR_HEAD, T.WD, T.ACCUM) == (4, 2e-5, 1e-3, 0.01, 16)
    assert T.MAX_TOKENS == 4096


def test_verdicts_and_markdown():
    q = dict(n_samples=10, n_mixed=2, auc={k: [0.7, 0.65, 0.75] for k in A.NAMES},
             tuned_minus_reader=[0.02, 0.01, 0.03], probe_minus_tuned=[0.01, -0.01, 0.03])
    R = dict(no_mention=q, all=q)
    V = A.verdicts(R)
    assert V == dict(F1=True, F2=False, F3=False)
    R["verdicts"] = V
    assert all(f"{k}," in A.markdown(R) for k in A.TEXT)


def test_checkpointing_passes_gradients_to_the_trained_layers():
    src = open(T.__file__).read()
    assert '"use_reentrant": False' in src and "received no gradient" in src
