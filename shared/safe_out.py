"""Write result files that hold text copied back from a rented pod.

Never follows a symlink (the run folder may come from an archive the pod built), and replaces
control and bidirectional-override characters, so the file is safe to print in a terminal.
"""
import os, re

_CTRL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f\u200e\u200f\u202a-\u202e\u2066-\u2069]")


def clean(text):
    return _CTRL.sub("?", text)


def write_text(path, text):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o644)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(clean(text))
