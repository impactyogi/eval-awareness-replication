import os, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import refit


def test_use_switches_every_module_that_fits():
    refit.use(refit.FITS["legacy"])
    assert all(m.logistic_fit is refit.FITS["legacy"] for m in (refit.metrics, refit.analyse_probe, refit.analyse_same))
    refit.use(refit.FITS["exact"])
    assert all(m.logistic_fit is refit.FITS["exact"] for m in (refit.metrics, refit.analyse_probe, refit.analyse_same))


def test_markdown_lists_changes_and_every_verdict():
    R = {"legacy": dict(s=dict(auc=[0.8, 0.7, 0.9], n=10, verdicts=dict(P1=True))),
         "exact": dict(s=dict(auc=[0.85, 0.75, 0.95], n=10, verdicts=dict(P1=True)))}
    md = refit.markdown(R)
    assert "| s.auc | 0.800 [0.700, 0.900] | 0.850 [0.750, 0.950] |" in md
    assert "| s.verdicts.P1 | holds | holds |" in md and "s.n" not in md
