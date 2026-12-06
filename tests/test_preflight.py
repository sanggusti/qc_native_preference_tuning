"""No-network tests for the finetune pre-flight gate."""

import pytest
from omegaconf import OmegaConf

from pipeline.preflight import check_finetune_cell, find_finetune
from src.utils.registry import load_series


def cleared(*codes):
    series = load_series("s01_language_medium")
    series.analysis.floor_cleared = list(codes)
    return series


def test_known_cell_returns_planner_derived_names():
    job = check_finetune_cell(
        cleared("jv"),
        benchmark="gsm8k",
        base="primary",
        language="jv",
        replicate=1,
        backend="autoscientist",
        hub_model_id="sanggusti/gsm8k-jv-s01_language_medium-gemma3-4b-r1",
        max_tier=0,
    )
    assert job["train_dataset"] == "sanggusti/gsm8k-jv"
    assert job["tier"] == 0


def test_unknown_cell_raises():
    with pytest.raises(ValueError, match="no autoscientist finetune cell"):
        check_finetune_cell(
            cleared("jv"),
            benchmark="gsm8k",
            base="primary",
            language="jv",
            replicate=9,
            backend="autoscientist",
            hub_model_id="sanggusti/gsm8k-jv-s01_language_medium-gemma3-4b-r9",
            max_tier=0,
        )


def test_hub_mismatch_raises_with_expected_name():
    with pytest.raises(ValueError, match="sanggusti/gsm8k-jv-s01_language_medium-gemma3-4b-r1"):
        check_finetune_cell(
            cleared("jv"),
            benchmark="gsm8k",
            base="primary",
            language="jv",
            replicate=1,
            backend="autoscientist",
            hub_model_id="sanggusti/gsm8k-jv-WRONG",
            max_tier=0,
        )


def test_tier_above_bought_raises():
    series = cleared("ace")
    expected = find_finetune(series, "gsm8k", "primary", "ace", "autoscientist", 1)
    assert expected["tier"] == 2
    with pytest.raises(ValueError, match="above the bought tier 0"):
        check_finetune_cell(
            series,
            benchmark="gsm8k",
            base="primary",
            language="ace",
            replicate=1,
            backend="autoscientist",
            hub_model_id=expected["model"],
            max_tier=0,
        )


def test_uncleared_language_raises():
    with pytest.raises(ValueError, match="has not cleared the Phase 2 floor rule"):
        check_finetune_cell(
            load_series("s01_language_medium"),
            benchmark="gsm8k",
            base="primary",
            language="jv",
            replicate=1,
            backend="autoscientist",
            hub_model_id="sanggusti/gsm8k-jv-s01_language_medium-gemma3-4b-r1",
            max_tier=0,
        )


def test_smoke_bypasses_tier_and_floor_but_requires_known_cell():
    job = check_finetune_cell(
        load_series("s01_language_medium"),
        benchmark="gsm8k",
        base="primary",
        language="ace",
        replicate=1,
        backend="autoscientist",
        hub_model_id=None,
        max_tier=0,
        smoke=True,
    )
    assert job["tier"] == 2
    with pytest.raises(ValueError, match="no autoscientist finetune cell"):
        check_finetune_cell(
            load_series("s01_language_medium"),
            benchmark="gsm8k",
            base="primary",
            language="jv",
            replicate=9,
            backend="autoscientist",
            hub_model_id=None,
            max_tier=0,
            smoke=True,
        )


def test_real_run_requires_hub_id():
    with pytest.raises(ValueError, match="hub_model_id is required"):
        check_finetune_cell(
            cleared("jv"),
            benchmark="gsm8k",
            base="primary",
            language="jv",
            replicate=1,
            backend="autoscientist",
            hub_model_id=None,
            max_tier=0,
        )


def test_allow_name_mismatch_skips_only_name_checks():
    job = check_finetune_cell(
        cleared("jv"),
        benchmark="gsm8k",
        base="primary",
        language="jv",
        replicate=1,
        backend="autoscientist",
        hub_model_id="sanggusti/dev-anything",
        max_tier=0,
        allow_name_mismatch=True,
    )
    assert job["tier"] == 0
    with pytest.raises(ValueError, match="explicit hub_model_id"):
        check_finetune_cell(
            cleared("jv"),
            benchmark="gsm8k",
            base="primary",
            language="jv",
            replicate=1,
            backend="autoscientist",
            hub_model_id=None,
            max_tier=0,
            allow_name_mismatch=True,
        )
    with pytest.raises(ValueError, match="above the bought tier"):
        check_finetune_cell(
            cleared("jv"),
            benchmark="gsm8k",
            base="primary",
            language="jv",
            replicate=1,
            backend="autoscientist",
            hub_model_id="sanggusti/dev-anything",
            max_tier=-1,
            allow_name_mismatch=True,
        )


def test_find_finetune_returns_none_for_unknown_tuple():
    series = load_series("s01_language_medium")
    assert (
        find_finetune(series, "gsm8k", "primary", "jv", "autoscientist", 9) is None
    )


def test_series_files_carry_empty_floor_cleared():
    for name in ("s01_language_medium", "s01_extended"):
        raw = OmegaConf.load(f"configs/series/{name}.yaml")
        assert raw.analysis.floor_cleared == []
