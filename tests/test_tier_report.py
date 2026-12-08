"""No-network tests for the tier-0 report driver (synthetic mini-matrix)."""

import pytest

from pipeline.evals.tier_report import (
    adjudicate_family,
    cell_runs,
    pooled_accuracy,
    primary_contrasts,
    replicate_panel,
)


def _samples(values, start=0):
    return [
        {"source_id": f"s{i}", "scores": {"match": v},
         "completion_words": 10, "cap_hit_approx": False}
        for i, v in enumerate(values, start)
    ]


def _cells():
    cells = {}
    spec = {
        ("en", "native"): [0.8, 0.8, 0.8],
        ("id", "native"): [0.7, 0.7, 0.7],
        ("id", "english_anchor"): [0.6, 0.6, 0.6],
        ("jv", "native"): [0.3, 0.3, 0.3],
        ("jv", "english_anchor"): [0.2, 0.2, 0.2],
        ("jv", "indonesian_anchor"): [0.25, 0.25, 0.25],
    }
    for (lang, cond), accs in spec.items():
        for rep, acc in enumerate(accs, 1):
            n1 = int(acc * 200)
            cells[("gsm8k", lang, cond, rep, None)] = _samples(
                [1.0] * n1 + [0.0] * (200 - n1))
    return cells


def test_cell_runs_orders_replicates():
    runs, scorer = cell_runs(_cells(), "gsm8k", "id", "native")
    assert scorer == "match"
    assert len(runs) == 3
    assert pooled_accuracy(runs) == 0.7


def test_primary_contrasts_family_and_verdicts():
    contrasts = primary_contrasts(_cells(), "gsm8k", ["id", "jv"], 500, 47)
    assert [c["label"] for c in contrasts] == [
        "Delta_en(id)", "Delta_en(jv)", "Delta_id(jv)"]
    assert contrasts[0]["estimate"] == pytest.approx(10.0)
    family = adjudicate_family(contrasts, 3.0)
    assert len(family) == 3
    assert all("verdict" in row and "p_holm" in row for row in family)
    assert family[0]["verdict"] == "different"


def test_replicate_panel_pools_native_cells():
    panel = replicate_panel(_cells(), "gsm8k", ["en", "id", "jv"], 47)
    assert panel["df"] == 6  # 3 languages x (3 - 1)
    assert panel["s_r"] == 0.0  # identical replicates
    assert panel["k"] == 3 and not panel["paused"]
