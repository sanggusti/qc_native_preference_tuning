"""No-network tests for the medpool M1 gate helpers (synthetic scores)."""

import pipeline.evals.medpool_m1_report as m1
from pipeline.evals.medpool_m1_report import BAR, discordance, ladder_row


def test_discordance_counts_flips_only():
    base = {"a": 1.0, "b": 0.0, "c": 1.0, "d": 0.0}
    variant = {"a": 0.0, "b": 1.0, "c": 1.0, "d": 0.0}
    fixed, broken = discordance(variant, base)
    assert (fixed, broken) == (1, 1)


def test_discordance_ignores_unshared_ids():
    base = {"a": 1.0}
    variant = {"a": 1.0, "zzz": 0.0}
    assert discordance(variant, base) == (0, 0)


def test_bar_matches_criterion_1():
    assert BAR == 0.626


def test_ladder_row_gating_and_reference(monkeypatch):
    ids = [f"item-{i:03d}" for i in range(250)]
    base = {i: 1.0 if n < 144 else 0.0 for n, i in enumerate(ids)}
    # variant fixes 2 base misses and breaks nothing: 146/250
    variant = dict(base)
    variant[ids[144]] = 1.0
    variant[ids[145]] = 1.0
    monkeypatch.setattr(m1, "cell_scores", lambda *a, **k: variant)
    row = ladder_row("v", "fake-dir", 894, 0.607, base)
    assert row["hits"] == 146
    assert row["accuracy"] == 146 / 250
    assert (row["fixed"], row["broken"]) == (2, 0)
    assert row["verdict"] == "FAIL"  # 0.584 below the 0.626 bar
    monkeypatch.setattr(m1, "cell_scores", lambda *a, **k: base)
    ref = ladder_row("base", "fake-dir", 0, None, base, gated=False)
    assert ref["verdict"] == "ref"
    assert (ref["fixed"], ref["broken"]) == (0, 0)
