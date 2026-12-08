"""No-network tests for the tier-0 report driver (synthetic mini-matrix)."""

import pytest

from pipeline.evals.tier_report import (
    cell_runs,
    contrast_discordance,
    family_languages,
    pooled_accuracy,
    primary_contrasts,
    replicate_panel,
    require_family_coverage,
)
from src.analysis.equivalence import summarize_primary_family


def _samples(values, start=0):
    return [
        {"source_id": f"s{i}", "scores": {"match": v},
         "completion_words": 10, "cap_hit_approx": False}
        for i, v in enumerate(values, start)
    ]


def _cells():
    cells = {}
    spec = {
        ("en", "native"): [0.8, 0.81, 0.79],
        ("id", "native"): [0.7, 0.71, 0.69],
        ("id", "english_anchor"): [0.6, 0.61, 0.59],
        ("jv", "native"): [0.3, 0.31, 0.29],
        ("jv", "english_anchor"): [0.2, 0.21, 0.19],
        ("jv", "indonesian_anchor"): [0.25, 0.26, 0.24],
    }
    for (lang, cond), accs in spec.items():
        for rep, acc in enumerate(accs, 1):
            n1 = int(acc * 200)
            cells[("gsm8k", lang, cond, rep, None)] = _samples(
                [1.0] * n1 + [0.0] * (200 - n1))
    return cells


def _series():
    return {
        "analysis": {"floor_cleared": ["en", "id", "jv"]},
        "conditions": {
            "english_anchor": {"train": "en"},
            "indonesian_anchor": {
                "train": "id", "exclude_eval_languages": ["en", "id"]},
        },
        "replicates": [1, 2, 3],
    }


def test_cell_runs_orders_replicates():
    runs, scorer = cell_runs(_cells(), "gsm8k", "id", "native")
    assert scorer == "match"
    assert [sum(run) for run in runs] == [140.0, 142.0, 138.0]
    assert pooled_accuracy(runs) == pytest.approx(0.7)


def test_family_languages_derive_from_series():
    delta_en, delta_id = family_languages(_series())
    assert delta_en == ["id", "jv"]
    assert delta_id == ["jv"]


def test_require_family_coverage_fails_loudly():
    require_family_coverage(_cells(), "gsm8k", ["id", "jv"], ["jv"], [1, 2, 3])
    cells = _cells()
    del cells[("gsm8k", "jv", "indonesian_anchor", 2, None)]
    with pytest.raises(ValueError, match="jv/indonesian_anchor"):
        require_family_coverage(cells, "gsm8k", ["id", "jv"], ["jv"], [1, 2, 3])


def test_primary_contrasts_anchor_minus_native():
    contrasts = primary_contrasts(_cells(), "gsm8k", ["id", "jv"], ["jv"], 500, 47)
    assert [(c["language"], c["kind"]) for c in contrasts] == [
        ("id", "Delta_en"), ("jv", "Delta_en"), ("jv", "Delta_id")]
    assert contrasts[0]["estimate"] == pytest.approx(-10.0)
    family = summarize_primary_family(contrasts, 3.0)
    assert len(family) == 3
    assert family[0]["difference"] == "different"
    assert family[0]["language"] == "id"


def test_equivalence_verdicts():
    tiny = [
        {"benchmark": "gsm8k", "language": "id", "kind": "Delta_en",
         "estimate": 0.5, "lo95": -1.0, "hi95": 2.0, "lo90": -0.5,
         "hi90": 1.5, "p_difference": 0.4},
    ]
    assert summarize_primary_family(tiny, 3.0)[0]["equivalence"] == "equivalent"
    wide = [dict(tiny[0], lo95=-5.0, hi95=5.0, lo90=-4.0, hi90=4.0)]
    assert summarize_primary_family(wide, 3.0)[0]["equivalence"] == "undetermined"


def test_replicate_panel_pools_with_paired_q():
    panel = replicate_panel(_cells(), "gsm8k", ["en", "id", "jv"], ["id", "jv"], ["jv"])
    assert panel["df"] == 6  # 3 languages x (3 - 1)
    assert panel["s_r"] > 0  # varying replicates
    assert 0 < panel["q"] <= 1.0
    assert panel["n"] == 200
    # At n=200 the item floor alone (6.3pts) exceeds the 5pt target: pause.
    assert panel["paused"] and panel["k"] is None


def test_contrast_discordance_uses_shared_items():
    q, n = contrast_discordance(_cells(), "gsm8k", "id", "native", "english_anchor")
    assert n == 200
    assert q == pytest.approx(0.1)
