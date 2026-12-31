"""No-network tests for choice-task mining/training parity with the eval."""

import pytest

from pipeline.datagenerator.rft_sample import (
    build_pair_row,
    load_input_rows,
    orchestrate,
    render_rft_prompt,
    select_pair,
    select_traces,
    trace_correct,
    validate_rows,
)
from pipeline.training.sft_finetune import (
    format_sft_example,
    format_sft_solution,
)
from src.utils.choice_prompt import (
    extract_choice_letter,
    render_choice_prompt,
)

CHOICES = ["Gastric fundus", "Pancreatic ring", "Pylorus", "Large bowel"]
TEMPLATE = (
    "Answer! Letters: {letters}.\n\nQuestion:\n{question}\n\nOptions:\n{choices}\n"
)


def test_render_choice_prompt_matches_inspect_renderer():
    from inspect_ai.solver._multiple_choice import prompt
    from inspect_ai.solver._task_state import Choices

    mine = render_choice_prompt(TEMPLATE, "Which?", CHOICES)
    theirs = prompt("Which?", Choices(CHOICES), TEMPLATE)
    assert mine == theirs
    assert mine == (
        "Answer! Letters: A,B,C,D.\n\nQuestion:\nWhich?\n\nOptions:\n"
        "A) Gastric fundus\nB) Pancreatic ring\nC) Pylorus\nD) Large bowel\n"
    )


def test_extract_choice_letter_edges():
    assert extract_choice_letter("think…\nANSWER: B", 4) == "B"
    assert extract_choice_letter("ANSWER: b", 4) == "B"
    assert extract_choice_letter("ANSWER: C.", 4) == "C"
    assert extract_choice_letter("ANSWER: A,", 4) == "A"
    assert extract_choice_letter("ANSWER: A\nANSWER: D", 4) == "D"
    assert extract_choice_letter("no answer here", 4) is None
    assert extract_choice_letter("ANSWER: AB", 4) is None
    assert extract_choice_letter("ANSWER: E", 4) is None
    assert extract_choice_letter("ANSWER: C", 2) is None


def test_trace_correct_letter_branch():
    assert trace_correct("…\nANSWER: B", "B", CHOICES) is True
    assert trace_correct("…\nANSWER: b.", "B", CHOICES) is True
    assert trace_correct("…\nANSWER: C", "B", CHOICES) is False
    assert trace_correct("no answer", "B", CHOICES) is False
    # numeric path untouched when no choices ride along
    assert trace_correct("work…\nANSWER: 42", "42") is True
    assert trace_correct("work…\nANSWER: 43", "42") is False


def test_render_rft_prompt_choice_and_numeric():
    assert render_rft_prompt("I", "Q?") == "I\n\nQ?"
    assert render_rft_prompt("T {letters} {question} {choices}", "Q?", ["x", "y"]) == (
        "T A,B Q? A) x\nB) y"
    )


def test_select_traces_and_pair_with_choices():
    good = "reasoning…\nANSWER: B"
    bad = "reasoning…\nANSWER: C"
    assert select_traces([bad, good], "B", 1, CHOICES) == [good]
    pair = select_pair([(0.0, bad), (0.7, good)], "B", CHOICES)
    assert pair == ((0.7, good), (0.0, bad))
    assert select_pair([(0.0, bad)], "B", CHOICES) is None
    row = build_pair_row(
        "s-1", "en", "source", "B", good, bad, 0.7, 0.0, "h", "v", CHOICES
    )
    assert (row["chosen"], row["rejected"]) == (good, bad)
    with pytest.raises(ValueError, match="misses the target"):
        build_pair_row("s-1", "en", "source", "B", bad, "r…\nANSWER: D",
                       0.7, 0.0, "h", "v", CHOICES)


def test_orchestrate_choice_rows(tmp_path):
    rows = [
        {"source_id": "s-1", "instruction": TEMPLATE, "question": "Q1?",
         "target": "B", "choices": CHOICES},
        {"source_id": "s-2", "instruction": TEMPLATE, "question": "Q2?",
         "target": "D", "choices": CHOICES},
    ]
    fns = {0.0: lambda prompts: ["r…\nANSWER: B", "r…\nANSWER: A"]}
    sidecar, report = orchestrate(
        rows, fns, 1, "v", "en", "source", "h",
        partial_path=tmp_path / "p.jsonl",
    )
    assert report["n_ok"] == 1 and report["uncovered"] == ["s-2"]
    assert sidecar[0]["id"] == "s-1"


def test_load_and_validate_choice_rows(tmp_path):
    import json

    path = tmp_path / "rows.jsonl"
    path.write_text(json.dumps({
        "id": "m-1", "instruction": TEMPLATE, "question": "Q?",
        "target": "B", "choices": CHOICES,
    }) + "\n")
    rows = load_input_rows(str(path), None)
    assert rows[0]["choices"] == CHOICES
    validate_rows(rows)
    with pytest.raises(ValueError, match="bad choices"):
        validate_rows([{"source_id": "m-2", "instruction": "I",
                        "question": "Q", "target": "A", "choices": ["only"]}])
    gsm = {"source_id": "g-1", "instruction": "I", "question": "Q",
           "target": "7", "choices": None}
    validate_rows([gsm])


def test_sft_formatters_with_and_without_choices():
    plain = {"instruction": "I", "question": "Q?", "target": "42"}
    assert format_sft_example(plain) == "I\n\nQ?\n\n42"
    choice = {"instruction": TEMPLATE, "question": "Q?", "target": "B",
              "choices": CHOICES}
    assert format_sft_example(choice) == (
        render_choice_prompt(TEMPLATE, "Q?", CHOICES) + "\n\nB"
    )
    sol = {"instruction": TEMPLATE, "question": "Q?", "answer": "r…\nANSWER: B",
           "choices": CHOICES}
    assert "A) Gastric fundus" in format_sft_solution(sol)
    assert format_sft_solution(sol).endswith("r…\nANSWER: B")


def test_sft_formatter_pickles_without_repo_imports():
    """cloudpickle must inline the helper: the Modal worker has no src/."""
    import sys

    modal_serialization = pytest.importorskip("modal._serialization")
    cloudpickle = modal_serialization.cloudpickle

    expected = (
        render_choice_prompt(TEMPLATE, "Q?", ["x", "y"]) + "\n\nA"
    )
    blob = cloudpickle.dumps(format_sft_solution)
    blocked = sys.modules.get("src.utils.choice_prompt")
    sys.modules["src.utils.choice_prompt"] = None  # type: ignore[assignment]
    try:
        restored = cloudpickle.loads(blob)
        out = restored({"instruction": TEMPLATE, "question": "Q?",
                        "answer": "A", "choices": ["x", "y"]})
        assert out == expected
    finally:
        if blocked is None:
            sys.modules.pop("src.utils.choice_prompt", None)
        else:
            sys.modules["src.utils.choice_prompt"] = blocked
