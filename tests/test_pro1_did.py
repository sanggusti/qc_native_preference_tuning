"""No-network tests for the pro1 DiD driver helpers with fixtures."""

from pipeline.evals.pro1_did import restrict, solved_ids


def test_solved_ids_flags_and_restrict_aligns():
    rows = [
        {"id": "b", "pro1_solved": True},
        {"id": "a", "pro1_solved": True},
        {"id": "c", "pro1_solved": False},
    ]
    assert solved_ids(rows) == {"a", "b"}
    scores = {"a": 1.0, "b": 0.0, "c": 1.0}
    assert restrict(scores, {"a", "b"}) == [1.0, 0.0]
    assert restrict(scores, {"b", "missing"}) == [0.0]
