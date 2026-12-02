"""Tests for the baseline composer on synthetic export-shaped cells."""

import hashlib
import random

import pytest

from src.analysis import baseline as base


def _samples(language, accuracy, n=40, scorers=("match", "numeric_match_locale"),
             seed=11, lid_leak=0.0):
    # Stable across processes (hash() salting broke CI once): md5, not hash().
    stable = int(hashlib.md5(f"{language}-{seed}".encode()).hexdigest(), 16)
    rng = random.Random(stable % (2 ** 31))
    n_hit = int(accuracy * n)
    return [
        {
            "source_id": f"s{i:02d}",
            "scores": {name: 1.0 if i < n_hit else 0.0 for name in scorers},
            "completion_words": 30 + i,
            "cap_hit_approx": i == n - 1,
            "lid_label": "id"
            if rng.random() < lid_leak and language != "id"
            else language,
        }
        for i in range(n)
    ]


def _cells():
    cells = {}
    for lang, acc in (("en", 0.8), ("id", 0.55), ("jv", 0.3)):
        samples = _samples(lang, acc, lid_leak=0.1 if lang != "en" else 0.0)
        if lang == "jv":  # locale-tolerant scoring repairs six strict misses
            for i in range(12, 18):
                samples[i]["scores"]["numeric_match_locale"] = 1.0
        cells[("gsm8k", lang)] = samples
    for lang, acc in (("en", 0.7), ("id", 0.5), ("jv", 0.35)):
        cells[("medpool", lang)] = _samples(
            lang, acc, scorers=("choice",), seed=23)
    return cells


def test_primary_scorer_prefers_locale_then_choice():
    assert base.primary_scorer([{"scores": {"match": 1, "numeric_match_locale": 1}}]) == "numeric_match_locale"
    assert base.primary_scorer([{"scores": {"choice": 1}}]) == "choice"
    assert base.primary_scorer([{"scores": {"other": 1}}]) == "other"
    with pytest.raises(ValueError):
        base.primary_scorer([{"scores": {}}])


def test_cell_summary_intervals_contain_estimate():
    summary = base.cell_summary([1.0] * 24 + [0.0] * 16, n_draws=500, seed=1)
    assert summary["accuracy"] == pytest.approx(0.6)
    assert summary["lo95"] < 0.6 < summary["hi95"]
    assert summary["wilson_lo"] < 0.6 < summary["wilson_hi"]
    assert summary["n"] == 40.0


def test_baseline_table_matches_hand_rescoring():
    cells = _cells()
    rows = {(r["benchmark"], r["language"]): r for r in base.baseline_table(cells, n_draws=500, seed=2)}
    for key, samples in cells.items():
        scorer = base.primary_scorer(samples)
        hand = sum(s["scores"][scorer] for s in samples) / len(samples)
        assert rows[key]["accuracy"] == pytest.approx(hand)
        assert rows[key]["n"] == len(samples)
    assert rows[("gsm8k", "en")]["accuracy"] == pytest.approx(0.8)


def test_scorer_gap_recovers_planted_repairs():
    gap = base.scorer_gap(_cells()[("gsm8k", "jv")], n_draws=500, seed=3)
    assert gap["estimate"] == pytest.approx(0.15)
    assert gap["lo95"] > 0
    assert base.scorer_gap(_cells()[("medpool", "jv")]) is None


def test_paired_values_join_on_shared_ids():
    left = _cells()[("gsm8k", "en")][:30]
    right = _cells()[("gsm8k", "jv")][10:]
    a, b = base.paired_values(left, right, "numeric_match_locale")
    assert len(a) == len(b) == 20
    pair = base.discordance_pair(a, b, len(a))
    assert 0 <= pair["discordance"] <= 1
    assert 0 <= pair["mcnemar_p"] <= 1
    assert pair["mde_paired"] > 0


def test_floor_verdicts_cover_all_branches():
    summaries = {
        "id": {"accuracy": 0.5, "wilson_lo": 0.4, "wilson_hi": 0.6},
        "min": {"accuracy": 0.1, "wilson_lo": 0.02, "wilson_hi": 0.14},
        "jv": {"accuracy": 0.2, "wilson_lo": 0.1, "wilson_hi": 0.3},
        "en": {"accuracy": 0.7, "wilson_lo": 0.6, "wilson_hi": 0.79},
    }
    rows = {r["language"]: r["verdict"] for r in base.floor_verdicts(
        summaries, {"id": 0.3, "min": 0.15, "jv": 0.25}, 0.8)}
    assert rows == {"id": "clears", "min": "fails", "jv": "undetermined", "en": "headroom"}
    missing = base.floor_verdicts({}, {"id": 0.3}, 0.8)
    assert missing[0]["verdict"] == "missing"


def test_cost_table_and_mgsm_check():
    rows = base.cost_table(_cells())
    assert {(r["benchmark"], r["language"]) for r in rows} == set(_cells())
    assert all(r["cap_hits"] == 1 for r in rows)
    check = base.mgsm_check([1.0] * 30 + [0.0] * 10, [True] * 10 + [False] * 30,
                            n_draws=500, seed=4)
    assert check["subset"] == pytest.approx(1.0)
    assert check["full"] == pytest.approx(0.75)


def test_write_report_artifacts_and_bit_identical_rerun(tmp_path):
    cells = _cells()
    order = ["en", "id", "jv"]
    kwargs = dict(floor={"id": 0.3, "min": 0.15}, ceiling_en=0.8,
                  fertility={"en": 1.3, "id": 1.6, "jv": 2.1},
                  exposure={"en": 1.0, "id": 1.4, "jv": 2.0},
                  n_draws=200, seed=5)
    first = base.write_report(cells, order, tmp_path / "a", **kwargs)
    second = base.write_report(cells, order, tmp_path / "b", **kwargs)
    assert set(first) == {"tables", "figures"}
    assert {"baseline", "pairs-gsm8k", "pairs-medpool", "floor", "cost"} <= set(first["tables"])
    assert {"levels-gsm8k", "levels-medpool", "scorer-gap-gsm8k",
            "discordance-gsm8k", "discordance-medpool", "fidelity",
            "exposure-gsm8k", "exposure-medpool"} <= set(first["figures"])
    for group in ("tables", "figures"):
        for name, rel in first[group].items():
            a = (tmp_path / "a" / rel).read_bytes()
            b = (tmp_path / "b" / second[group][name]).read_bytes()
            assert a and a == b


def test_fidelity_shares_sum_to_one():
    shares = base.fidelity_shares(_cells()[("gsm8k", "jv")])
    assert abs(sum(shares.values()) - 1.0) < 1e-9
    assert shares.get("id", 0.0) > 0


def test_flores_table_medians_and_verdicts():
    rows = {r["language"]: r for r in base.flores_table(
        {"jv": [50.0, 52.0, 48.0], "bug": [20.0, 25.0, 22.0]},
        {"jv": [30.0, 32.0, 28.0], "bug": [40.0, 42.0, 38.0]})}
    assert rows["jv"]["adapt_median"] == 50.0
    assert rows["jv"]["floor"] == "pass" and rows["jv"]["leakage"] == "pass"
    assert rows["bug"]["floor"] == "fail" and rows["bug"]["leakage"] == "fail"


def test_grouped_fidelity_collapses_to_target_pivot_other():
    grouped = base.grouped_fidelity(
        {"jav_Latn": 0.1, "ind_Latn": 0.8, "eng_Latn": 0.1}, "jav_Latn")
    assert grouped == {"target": 0.1, "ind_Latn": 0.8, "other": 0.1}
    same = base.grouped_fidelity({"ind_Latn": 0.9, "eng_Latn": 0.1}, "ind_Latn")
    assert same == {"target": 0.9, "other": 0.1}
