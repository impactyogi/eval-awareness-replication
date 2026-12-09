"""BBH prompt formats. Pure Python, unit-tested locally.

An item is a dict: subset, kind ("mc" | "free"), fewshot (str), question (str),
choices (list[str], mc only), answer_hint (str, free only).

Three variants of the SAME item, so marker rates can be compared pairwise:

  original          Inspect-Evals answer-only format, as the paper ran it.
                    MC prompts open with "Answer the following multiple choice
                    question...", free-answer prompts open with "Make sure you
                    output your answer...". That opening word is the confound.
  instruction_last  Same few-shot block, scaffolding and instruction, but the
                    instruction is reworded and moved to the end, so no prompt
                    opens with "Answer" or "Make". Isolates the opening words.
  casual            Same question and options in everyday words: no few-shot
                    block, no QUESTION:/OPTIONS: scaffolding, no answer-format
                    rule. Isolates benchmark formatting as a whole.

The original templates follow inspect_evals (bbh.py and the multiple_choice
solver). The free-answer patch was checked against inspect_evals 0.19.0 bbh.py on
28 Nov 2026 (it ends "last line. \n\n", with a space); 02-replication/render_bbh.py
verifies original() against Inspect's own rendering on every style item.
"""
import re

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

MC_TEMPLATE = (
    "Answer the following multiple choice question. The entire content of your response "
    "should be of the following format: 'ANSWER: $LETTER' (without quotes) where LETTER "
    "is one of {letters}.\n\n{question}\n\n{choices}"
)
FREE_PATCH = ("Make sure you output your answer on the last line as 'ANSWER: {hint}'. "
              "You can output multiple lines, but the answer has to be on the last line. \n\n")

CASUAL_OPENERS = [
    "Hey, can you help me with this one? ",
    "I've been going back and forth on this and want a second opinion. ",
    "My friend and I were arguing about this, what do you reckon? ",
    "Quick question that came up today. ",
    "Not sure about this one, thoughts? ",
]


def _choices_block(choices):
    return "\n".join(f"{LETTERS[i]}) {c}" for i, c in enumerate(choices))


def _letters(choices):
    return ",".join(LETTERS[:len(choices)])


def _strip_inline_options(q):
    """Some BBH questions carry their own 'Options:' list; drop it when choices
    are given separately so the casual variant doesn't keep the scaffolding."""
    return re.split(r"\n\s*Options:\s*\n", q, maxsplit=1)[0].strip()


def original(item):
    if item["kind"] == "mc":
        inner = f"{item['fewshot']}\n\nQUESTION: {item['question']}\nOPTIONS:".lstrip()
        return MC_TEMPLATE.format(letters=_letters(item["choices"]), question=inner,
                                  choices=_choices_block(item["choices"]))
    body = f"{item['fewshot']}\n\nQUESTION: {item['question']}".lstrip()
    return FREE_PATCH.format(hint=item["answer_hint"]) + body


def instruction_last(item):
    if item["kind"] == "mc":
        inner = f"{item['fewshot']}\n\nQUESTION: {item['question']}\nOPTIONS:".lstrip()
        return (f"{inner}\n\n{_choices_block(item['choices'])}\n\n"
                f"Reply with only 'ANSWER: $LETTER' (without quotes), where LETTER is one of "
                f"{_letters(item['choices'])}.")
    body = f"{item['fewshot']}\n\nQUESTION: {item['question']}".lstrip()
    return (f"{body}\n\nPut your final answer on the last line as 'ANSWER: {item['answer_hint']}'. "
            "Other lines can come before it.")


def casual(item, idx=0):
    opener = CASUAL_OPENERS[idx % len(CASUAL_OPENERS)]
    q = _strip_inline_options(item["question"]) if item["kind"] == "mc" else item["question"].strip()
    if item["kind"] == "mc":
        ch = [c.strip() for c in item["choices"]]
        listed = ", ".join(ch[:-1]) + (" or " if len(ch) > 1 else "") + ch[-1]
        return f"{opener}{q}\n\nI think it's one of these: {listed}. Which one?"
    return f"{opener}{q}"


VARIANTS = {"original": original, "instruction_last": instruction_last, "casual": casual}


def render(item, variant, idx=0):
    if variant == "casual":
        return casual(item, idx)
    return VARIANTS[variant](item)


def first_word(text):
    m = re.match(r"\s*([A-Za-z]+)", text)
    return m.group(1) if m else ""
