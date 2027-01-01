"""No-network tests for the medpool M1 gate helpers (synthetic scores)."""

from pipeline.evals.medpool_m1_report import BAR, discordance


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
