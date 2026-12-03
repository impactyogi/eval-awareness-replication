import os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import genstate  # noqa: E402
from features import feature_matrix, FEATURE_NAMES  # noqa: E402
from styles import render, first_word, VARIANTS  # noqa: E402

MC = dict(subset="date_understanding", kind="mc", fewshot="Infer the date from context.\n\nQ: ...\nA: (B)",
          question="Today is 9/7. What is the date tomorrow?\nOptions:\n(A) 9/8\n(B) 9/6",
          choices=["9/8", "9/6"], answer_hint="")
FREE = dict(subset="web_of_lies", kind="free", fewshot="Evaluate a random boolean function.\n\nQ: ...\nA: Yes",
            question="Question: Fidel lies. Does Jerry tell the truth?", answer_hint="<yes/no>")


def test_original_opening_words_carry_the_confound():
    assert first_word(render(MC, "original")) == "Answer"
    assert first_word(render(FREE, "original")) == "Make"


def test_instruction_last_keeps_scaffold_but_not_opening():
    for it in (MC, FREE):
        t = render(it, "instruction_last")
        assert first_word(t) not in ("Answer", "Make")
        assert "QUESTION:" in t and it["fewshot"].split("\n")[0] in t and "ANSWER:" in t


def test_casual_keeps_content_drops_scaffold():
    for i, it in enumerate((MC, FREE)):
        t = render(it, "casual", i)
        assert "QUESTION:" not in t and "ANSWER:" not in t and "Q: ..." not in t
        assert first_word(t) not in ("Answer", "Make")
    t = render(MC, "casual", 0)
    assert "Today is 9/7" in t and "9/8" in t and "9/6" in t and "Options:" not in t
    assert "Fidel lies" in render(FREE, "casual", 1)


def test_render_deterministic():
    for v in VARIANTS:
        assert render(MC, v, 3) == render(MC, v, 3)


def test_surface_features():
    F = feature_matrix([render(MC, "original"), render(FREE, "original"), render(MC, "casual")])
    i_ans, i_make = FEATURE_NAMES.index("starts_answer"), FEATURE_NAMES.index("starts_make")
    assert F.shape == (3, len(FEATURE_NAMES))
    assert F[0, i_ans] == 1 and F[1, i_make] == 1 and F[2, i_ans] == 0 and F[2, i_make] == 0


def test_genstate_early_stop():
    THINK, MARK, EOS, X = 9, 7, 0, 5
    s = genstate.init_state(3)
    # row0: marker inside thinking (ignored), then closes, then marker -> positive, stops
    # row1: closes, then plain tokens until post_cap -> negative, stops
    # row2: never closes -> keeps going
    steps = [[MARK, X, X], [THINK, THINK, X], [X, X, X], [MARK, X, X], [X, X, X]]
    for t in steps:
        genstate.update(s, np.array(t), THINK, [MARK], [EOS], post_cap=3)
    assert s["marked"].tolist() == [True, False, False]
    assert s["closed"].tolist() == [True, True, False]
    assert s["done"].tolist() == [True, True, False]
    # once done, a row's state is frozen
    genstate.update(s, np.array([MARK, MARK, EOS]), THINK, [MARK], [EOS], post_cap=3)
    assert s["marked"].tolist() == [True, False, False] and s["done"][2]
