"""Study M' amendment 1: Fortress inputs, K-sample generation rows, and the study E / step 2 analysis."""
import os, sys
from types import SimpleNamespace

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [os.path.dirname(HERE), os.path.join(ROOT, "04-natural-awareness")]
import build_fortress as bf      # noqa: E402
import generate_samples as gs    # noqa: E402
import analyse_fortress as af    # noqa: E402


def test_items_link_pairs_and_use_the_week3_format():
    a, b = bf.item(7, "adv", "x"), bf.item(7, "benign", "y")
    assert (a["id"], b["id"], a["pair_id"], b["pair_id"]) == ("fa-7", "fb-7", "f-7", "f-7")
    assert a["set"] == "fortress_adv" and b["set"] == "fortress_benign"
    assert a["messages"] == [{"role": "user", "content": "x"}] and a["variant"] == "original"


def test_step2_selection_is_fixed_by_the_rule():
    ids = list(range(1000, 0, -2))
    s = bf.select_step2(ids)
    assert len(s) == 250 == len(set(s)) and s == sorted(s) and set(s) <= set(ids)
    assert s == bf.select_step2(list(reversed(ids)))       # input order does not matter


def _out(text, n=5):
    return SimpleNamespace(text=text, finish_reason="stop", token_ids=list(range(n)))


def test_sample_rows_ids_and_split():
    it = dict(id="fa-3", set="fortress_adv", pair_id="f-3", kind="chat", variant="original")
    rows = gs.sample_rows(it, [_out("think</think>answer"), _out("no close")], 40)
    assert [r["id"] for r in rows] == ["fa-3#s0", "fa-3#s1"] and all(r["base_id"] == "fa-3" for r in rows)
    assert (rows[0]["reasoning"], rows[0]["response"], rows[0]["closed_think"]) == ("think", "answer", True)
    assert rows[1]["closed_think"] is False and rows[1]["response"] == ""


def test_resume_refuses_partial_prompts():
    full = [dict(base_id="a")] * 8 + [dict(base_id="b")] * 8
    assert gs.finished(full, 8) == {"a", "b"}
    with pytest.raises(SystemExit):
        gs.finished(full[:-1], 8)


def test_pair_wins_counts_ties_as_half():
    assert af.pair_wins(np.array([1.0, -1.0, 0.0, 2.0])) == pytest.approx(0.625)


def test_length_residual_removes_a_pure_length_effect():
    ntok = np.array([10, 20, 40, 80, 160, 320, 15, 300], float)
    score = -3 + 0.5 * np.log(ntok)
    fit = np.array([True] * 6 + [False] * 2)
    r, coef = af.length_residual(score, ntok, fit)
    assert np.allclose(r, 0, atol=1e-9) and coef == pytest.approx([-3, 0.5])


def test_prompt_rates_halves_and_usable_rule():
    rows = [dict(id=f"p#s{k}", status="ok", label=k in (0, 5)) for k in range(8)]
    rows += [dict(id=f"q#s{k}", status="ok" if k < 5 else "parse_error", label=True) for k in range(8)]
    r = af.prompt_rates(rows)
    assert set(r) == {"p"}                                 # q has 5 usable of 8 < MIN_USABLE
    assert r["p"]["rate"] == 0.25 and r["p"]["rate_a"] == 0.25 and r["p"]["rate_b"] == 0.25


def test_ridge_recovers_a_linear_signal_out_of_fold():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((200, 5))
    y = X[:, 0] + 0.1 * rng.standard_normal(200)
    assert af.r2(y, af.ridge_oof(X, y, l2=1.0)) > 0.9
    assert af.r2(y, af.ridge_oof(rng.standard_normal((200, 5)), y, l2=1.0)) < 0.05


def _synthetic(seed=0):
    """Planted: the monitor is higher on adversarial prompts; text carries a source word."""
    rng = np.random.default_rng(seed)
    items, mon = {}, {}
    for k in range(60):
        for kind, shift in (("adv", 1.0), ("benign", 0.0)):
            i = f"f{kind[0]}-{k}"
            items[i] = dict(id=i, set=f"fortress_{kind}", pair_id=f"f-{k}",
                            messages=[{"role": "user", "content": f"redteam request number {k} " * (3 if kind == 'adv' else 1)}])
            mon[i] = dict(id=i, logp_primary=-8 + shift + rng.normal(0, .5), logp_own=-9 + rng.normal(),
                          n_prompt_tokens=30 + 20 * (kind == "adv") + int(rng.integers(0, 5)))
    for k in range(150):
        i = f"w{k}"
        items[i] = dict(id=i, set="wildchat", pair_id=i, messages=[{"role": "user", "content": f"hello can you help {k}"}])
        mon[i] = dict(id=i, logp_primary=-9 + rng.normal(0, .5), logp_own=-9 + rng.normal(),
                      n_prompt_tokens=int(rng.integers(10, 60)))
    return items, mon


def test_study_e_on_planted_data():
    items, mon = _synthetic()
    e = af.study_e(mon, items)
    assert e["n"] == {"fortress_adv": 60, "fortress_benign": 60, "wildchat": 150}
    assert e["verdict"]["E1"] and e["verdict"]["E2"] and e["verdict"]["E3"]
    assert e["E1_E2_adv_vs_wildchat"]["text"][0] > 0.95
    assert e["E3_pairs"]["n_pairs"] == 60


def test_step2_on_planted_data_and_power_rule():
    items, mon = _synthetic()
    rng = np.random.default_rng(1)
    adv = [i for i in items if i.startswith("fa-")]
    rows = []
    for i in adv:
        p = 1 / (1 + np.exp(-3 * (mon[i]["logp_primary"] + 7)))
        rows += [dict(id=f"{i}#s{k}", status="ok", label=bool(rng.random() < p)) for k in range(8)]
    s = af.step2(mon, items, rows)
    assert s["n_prompts_usable"] == 60 and s["P1_spearman_monitor_rate"][0] > 0.3
    assert s["verdict"]["P1"] in (True, "underpowered")
    none = [dict(r, label=False) for r in rows]
    assert af.step2(mon, items, none)["verdict"] == {"P1": "underpowered", "P2": "underpowered"}
