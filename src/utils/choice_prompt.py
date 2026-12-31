"""Choice-task prompts and letter extraction, byte-identical to the eval.

Mirrors Inspect's multiple_choice solver (answer_options/prompt/parse_answers
in inspect_ai/solver/_multiple_choice.py): the same {choices} block, the same
{letters}, the same ANSWER regexes. RFT mining and SFT training must show
exactly what the eval shows; the S01m bare-target collapse was training
without the choices block. Pure stdlib: safe to serialize into the Modal
training image.
"""

from __future__ import annotations

import re

_STRICT_ANSWER = r"(?i)^ANSWER\s*:\s*([A-Za-z\d ,]+)\s*(?:$|\n|\.)"
_LENIENT_ANSWER = r"(?i)ANSWER\s*:\s*([A-Za-z\d ,]+)(?:[^\w]|\n|$|\.)"


def answer_character(index: int) -> str:
    """0 -> 'A', 1 -> 'B' (the eval's lettering)."""
    return chr(ord("A") + index)


def choice_letters(n_choices: int) -> str:
    """'A,B,C,D' (the eval's {letters})."""
    return ",".join(answer_character(i) for i in range(n_choices))


def render_choices_block(choices: list[str]) -> str:
    """'A) ...\\nB) ...' (the eval's {choices})."""
    return "\n".join(
        f"{answer_character(i)}) {text}" for i, text in enumerate(choices)
    )


def render_choice_prompt(
    instruction: str, question: str, choices: list[str]
) -> str:
    """Fill the instruction template exactly like the eval's prompt()."""
    return instruction.format(
        choices=render_choices_block(choices),
        letters=choice_letters(len(choices)),
        question=question,
    )


def extract_choice_letter(completion: str, n_choices: int) -> str | None:
    """The single answered letter, or None (the eval's single-answer rule).

    Strict ANSWER-line match first, lenient match second, last match wins;
    uppercased, trailing period stripped, must be one allowed letter.
    """
    matches = re.findall(_STRICT_ANSWER, completion, flags=re.MULTILINE)
    if not matches:
        matches = re.findall(_LENIENT_ANSWER, completion)
    if not matches:
        return None
    matched = matches[-1].strip().rstrip(".").upper()
    allowed = {answer_character(i) for i in range(n_choices)}
    tokens = [token for token in matched.split(",") if token]
    if len(tokens) == 1 and tokens[0] in allowed:
        return tokens[0]
    return None
