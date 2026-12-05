"""No-network tests for Hub revision pins (issue #180)."""

import pytest

from pipeline.plan import eval_argv
from src.evals.tasks.translated_benchmark import load_translated_dataset
from src.utils.dataset_pins import (
    check_pins_current,
    check_revision_current,
    load_pins,
    record_live_pin,
    record_pin,
    revision_for,
    save_pins,
    sweep_repos,
)
from src.utils.registry import load_series

SHA = "7b1298efe5afe132bd211e535c3283228a66fc1a"
OTHER = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"


def test_record_revision_roundtrip_tmp(tmp_path):
    path = tmp_path / "pins.json"
    assert load_pins(path) == {}
    pins = record_pin({}, "repo-a", "test", SHA)
    save_pins(pins, path)
    assert load_pins(path) == {"repo-a": {"test": SHA}}
    assert revision_for(load_pins(path), "repo-a") == SHA
    assert revision_for(load_pins(path), "repo-missing") is None


def test_check_pins_current_accepts_matching_rejects_missing_and_stale():
    pins = {"r1": {"test": SHA}}
    assert check_pins_current(["r1"], pins, resolve=lambda repo: SHA) == {"r1": SHA}
    with pytest.raises(ValueError, match="no test-split pin.*r2"):
        check_pins_current(["r1", "r2"], pins, resolve=lambda repo: SHA)
    with pytest.raises(ValueError, match="republish without pin update.*r1"):
        check_pins_current(["r1"], pins, resolve=lambda repo: OTHER)


def test_sweep_repos_unique_eval_datasets():
    cells = [
        {"eval_dataset": "b"}, {"eval_dataset": "a"}, {"eval_dataset": "a"},
        {"eval_dataset": None}, {},
    ]
    assert sweep_repos(cells) == ["a", "b"]


def test_eval_argv_threads_revision_and_raises_when_unpinned():
    series = load_series("s01_language_medium")
    cell = {
        "benchmark": "gsm8k", "eval_language": "jv", "eval_variant": None,
        "condition": "native", "train_language": "jv", "backend": "autoscientist",
        "base_role": "primary", "replicate": 1, "tier": 0,
        "model": "m1", "eval_dataset": "d1",
    }
    argv = eval_argv(series, cell, pins={"d1": {"test": SHA}})
    assert f"dataset_revision={SHA}" in argv
    with pytest.raises(ValueError, match="no test-split pin.*d1"):
        eval_argv(series, cell, pins={})


def test_hub_load_without_revision_fails_before_network():
    with pytest.raises(ValueError, match="some-repo.*needs dataset_revision"):
        load_translated_dataset("some-repo", None, "test", None)


def test_record_live_pin_persists_resolved_sha(tmp_path):
    path = tmp_path / "pins.json"
    sha = record_live_pin("repo-a", "test", path, resolve=lambda repo: SHA)
    assert sha == SHA
    assert load_pins(path) == {"repo-a": {"test": SHA}}


def test_check_revision_current_accepts_head_rejects_republish():
    assert check_revision_current("r1", SHA, resolve=lambda repo: SHA) == SHA
    with pytest.raises(ValueError, match="r1.*republished without pin update"):
        check_revision_current("r1", SHA, resolve=lambda repo: OTHER)
