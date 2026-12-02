"""No-network tests for the Belebele probe task (issue #130)."""

from pathlib import Path

import pytest
from inspect_ai import Task

from src.evals.tasks.belebele_probe import belebele_probe, belebele_record_to_sample

FIXTURE = str(Path(__file__).parent / "fixtures" / "belebele_id_sample.jsonl")


def test_record_mapping_targets_letter_and_metadata():
    sample = belebele_record_to_sample({
        "link": "L", "flores_passage": "P", "question": "Q?",
        "mc_answer1": "a", "mc_answer2": "b", "mc_answer3": "c",
        "mc_answer4": "d", "correct_answer_num": 3,
        "dialect": "ind_Latn", "language": "id",
    })
    assert sample.target == "C"
    assert sample.choices == ["a", "b", "c", "d"]
    assert "P" in sample.input and "Q?" in sample.input
    assert sample.metadata["source_id"] == "L#q"
    assert sample.metadata["language"] == "id"


def test_shared_passage_link_yields_unique_ids():
    first = belebele_record_to_sample({
        "link": "L", "question_number": 1, "flores_passage": "P",
        "question": "Q1?", "mc_answer1": "a", "mc_answer2": "b",
        "mc_answer3": "c", "mc_answer4": "d", "correct_answer_num": 1,
    })
    second = belebele_record_to_sample({
        "link": "L", "question_number": 2, "flores_passage": "P",
        "question": "Q2?", "mc_answer1": "a", "mc_answer2": "b",
        "mc_answer3": "c", "mc_answer4": "d", "correct_answer_num": 2,
    })
    assert first.id != second.id
    assert first.id == "L#q1"


def test_fixture_task_builds_with_choice_layout():
    result = belebele_probe(language="id", dataset_path=FIXTURE)
    assert isinstance(result, Task)
    assert result.metadata == {"probe": "belebele", "language": "id", "dataset": "belebele_id_local"}
    assert len(result.dataset) == 2
    assert result.dataset[0].target == "B"
    assert len(result.dataset[0].choices) == 4
    assert len(result.scorer) == 1


def test_unknown_language_rejected():
    with pytest.raises(ValueError, match="unknown probe language"):
        belebele_probe(language="xx", dataset_path=FIXTURE)
