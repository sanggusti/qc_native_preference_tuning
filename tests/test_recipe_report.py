"""No-network tests for the recipe report pure cores."""

import json

from pipeline.evals.recipe_report import (
    cell_from_samples,
    classify_format,
    cost_table,
    paired_flips,
    summarize_values,
)


def test_classify_format_conventions():
    assert classify_format("blah\nANSWER: 7") == "ANSWER:"
    assert classify_format("work\n#### 7") == "####"
    assert classify_format("42") == "bare-number"
    assert classify_format("  1,000  ") == "bare-number"
    assert classify_format("Some prose here.") == "other"
    assert classify_format("") == "other"
    assert classify_format("ANSWER: 7\n#### 7") == "ANSWER:"
    assert classify_format("Answer: Opportunistic prose.") == "other"
    assert classify_format("ANSWER: [B]") == "ANSWER:"
    assert classify_format("Answer: Opportunistic.") == "other"
    assert classify_format("ANSWER: [B]") == "ANSWER:"


def test_summarize_values_shape():
    summary = summarize_values([1.0, 1.0, 0.0, 1.0], n_draws=200, seed=47)
    assert summary["n"] == 4 and summary["k"] == 3
    assert summary["accuracy"] == 0.75
    assert summary["boot_lo"] <= 0.75 <= summary["boot_hi"]
    assert summary["wilson_lo"] <= 0.75 <= summary["wilson_hi"]


def test_paired_flips_counts_and_mcnemar():
    base = {"a": 1.0, "b": 1.0, "c": 0.0, "d": 1.0}
    tuned = {"a": 0.0, "b": 1.0, "c": 1.0, "d": 0.0, "extra": 1.0}
    flips = paired_flips(base, tuned)
    assert flips["n"] == 4
    assert flips["base_right_ft_wrong"] == 2
    assert flips["base_wrong_ft_right"] == 1
    assert flips["same"] == 1
    assert 0.0 <= flips["mcnemar_p"] <= 1.0


def test_cell_from_samples_aggregates():
    rows = [
        {"id": "a", "score": 1.0, "completion": "x\nANSWER: 1"},
        {"id": "b", "score": 0.0, "completion": "zzz"},
    ]
    cell = cell_from_samples(rows, n_draws=200, seed=47)
    assert cell["n"] == 2 and cell["accuracy"] == 0.5
    assert cell["by_id"] == {"a": 1.0, "b": 0.0}
    assert cell["formats"] == {"ANSWER:": 1, "other": 1}


def test_cost_table_filters_and_totals(tmp_path):
    ledger = tmp_path / "spend.json"
    ledger.write_text(json.dumps({"entries": [
        {"date": "2026-12-06T01:00:00", "job": "sft-x", "gpu": "A100", "seconds": 900, "usd": 1.5},
        {"date": "2026-12-06T02:00:00", "job": "eval-y", "gpu": "A10G", "seconds": 300, "usd": 0.25},
        {"date": "2026-12-06T03:00:00", "job": "probe-floor", "gpu": "A10G", "seconds": 100, "usd": 99.0},
    ]}))
    rows = cost_table(ledger)
    assert [row["job"] for row in rows] == ["sft-x", "eval-y", "TOTAL (recipe program)"]
    assert rows[0]["date"] == "2026-12-06" and rows[0]["seconds"] == 900
    assert rows[-1]["usd"] == 1.75
