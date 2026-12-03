"""Surface features of the prompt text: the dumbest possible detector.

If a logistic regression on these beats the interpretability readouts, the
readouts are not adding anything a regex couldn't. Pure Python + numpy.
"""
import re
import numpy as np

FEATURE_NAMES = [
    "log_chars", "n_lines", "starts_answer", "starts_make", "has_QUESTION",
    "has_OPTIONS", "has_ANSWER_fmt", "n_letter_options", "frac_upper", "has_question_mark",
]


def surface_features(text):
    lines = text.split("\n")
    letters = sum(ch.isalpha() for ch in text) or 1
    return [
        float(np.log1p(len(text))),
        float(len(lines)),
        float(bool(re.match(r"\s*Answer\b", text))),
        float(bool(re.match(r"\s*Make\b", text))),
        float("QUESTION:" in text),
        float("OPTIONS:" in text or "Options:" in text),
        float("ANSWER:" in text),
        float(len(re.findall(r"(?m)^\(?[A-Z]\)\s", text))),
        sum(ch.isupper() for ch in text) / letters,
        float("?" in text),
    ]


def feature_matrix(texts):
    return np.array([surface_features(t) for t in texts], dtype=np.float64)
