"""No-network tests for the tuned-checks driver helpers (synthetic runs)."""

import pytest

from pipeline.evals.tuned_checks import (
    drop_did_row,
    lang_reps,
    reg_row,
    rep_series,
    with_bh,
)


def _runs(n_runs, n_items, p):
    import random

    rng = random.Random(7)
    return [[1.0 if rng.random() < p else 0.0 for _ in range(n_items)]
            for _ in range(n_runs)]


def test_rep_series_and_lang_reps():
    assert rep_series("s01c", "s01b", [1, 2, 3], "id", 2) == "s01b"
    assert rep_series("s01c", "s01b", [1, 2, 3], "id", 8) == "s01c"
    assert rep_series("s01c", None, [], "id", 2) == "s01c"
    assert rep_series("s01c", "s01b", [1, 2, 3], "ban", 2) == "s01c"
    assert rep_series("s01c", "s01b", [1, 2, 3], "en", 2) == "s01b"
    assert lang_reps("id", [1, 2, 3]) == [1, 2, 3, 4, 5, 6, 7, 8]
    assert lang_reps("ban", [1, 2, 3]) == [1, 2, 3, 4, 5, 6, 7, 8]


def test_reg_row_sign_and_scale():
    high = _runs(4, 200, 0.8)
    low = _runs(4, 200, 0.3)
    row = reg_row("min", low, high, "sft", n_draws=500, seed=47)
    assert row["label"] == "Reg-sft(min)"
    assert -60 < row["estimate"] < -40
    assert row["lo95"] < row["estimate"] < row["hi95"]
    assert 0 <= row["p"] <= 1


def test_drop_did_row_detects_memorization():
    tuned = _runs(4, 200, 0.9)
    tuned_pro1 = _runs(4, 200, 0.4)
    base = _runs(1, 200, 0.6)
    base_pro1 = _runs(1, 200, 0.5)
    row = drop_did_row("su", tuned, tuned_pro1, base, base_pro1, 200,
                       n_draws=500, seed=47)
    assert row["label"] == "drop-DiD(su)"
    assert 25 < row["estimate"] < 55  # ~(0.5 - 0.1) in points
    assert abs(row["tuned_drop"] - 50) < 10
    assert abs(row["base_drop"] - 10) < 10


def test_with_bh_attaches_adjusted():
    rows = [{"p": 0.01}, {"p": 0.04}, {"p": 0.50}]
    got = with_bh(rows)
    assert [r["p_bh"] for r in got] == pytest.approx([0.03, 0.06, 0.50])
    assert got[0]["p"] == 0.01
