"""No-network unit tests for the server-cycle wrapper."""

import json

import pytest

from pipeline.evals.cycle_server import (
    build_deploy_command,
    build_stop_command,
    endpoints_entry,
    normalize_base_url,
    poll_served_model,
    served_model_id,
    write_endpoints_json,
)


def test_stop_before_deploy_commands_bake_model_id():
    assert build_stop_command() == [
        "modal", "app", "stop", "qc-native-preference-eval", "--yes",
    ]
    argv, env = build_deploy_command("org/ckpt", gpu="A10G")
    assert argv == ["modal", "deploy", "pipeline/evals/serve_modal.py"]
    assert env == {
        "QC_SERVE_MODEL_ID": "org/ckpt",
        "QC_SERVE_GPU": "A10G",
        "MODAL_IMAGE_BUILDER_VERSION": "2025.06",
    }


def test_stop_quiet_if_stopped(monkeypatch):
    import pipeline.evals.cycle_server as cyc

    monkeypatch.setattr(cyc, "run_command", lambda argv: (_ for _ in ()).throw(
        RuntimeError("modal app stop x --yes failed: App is already stopped.")))
    cyc.stop_quiet_if_stopped()  # must not raise
    monkeypatch.setattr(cyc, "run_command", lambda argv: (_ for _ in ()).throw(
        RuntimeError("modal app stop x --yes failed: boom")))
    with pytest.raises(RuntimeError, match="boom"):
        cyc.stop_quiet_if_stopped()


def test_served_model_id_first_entry_or_none():
    assert served_model_id({"data": [{"id": "a"}, {"id": "b"}]}) == "a"
    assert served_model_id({"data": []}) is None
    assert served_model_id({}) is None
    assert served_model_id({"data": [{"nope": 1}]}) is None
    assert served_model_id({"data": ["a"]}) is None


def test_normalize_base_url_requires_v1():
    assert normalize_base_url("https://x.modal.run/v1") == "https://x.modal.run/v1"
    assert normalize_base_url("https://x.modal.run/v1/") == "https://x.modal.run/v1"
    with pytest.raises(ValueError, match="must end in /v1"):
        normalize_base_url("https://x.modal.run")


def test_poll_returns_on_exact_id_ignores_transients():
    calls = iter([RuntimeError("cold"), {"data": [{"id": "old"}]}, {"data": [{"id": "new"}]}])

    def fetch():
        value = next(calls)
        if isinstance(value, Exception):
            raise value
        return value

    assert poll_served_model("new", fetch, timeout_seconds=60, interval_seconds=0,
                             sleep=lambda _: None) == "new"


def test_poll_times_out_on_wrong_id():
    with pytest.raises(TimeoutError, match="expected 'want'"):
        poll_served_model("want", lambda: {"data": [{"id": "other"}]},
                          timeout_seconds=0, interval_seconds=0,
                          sleep=lambda _: None)


def test_endpoints_entry_and_json_round_trip(tmp_path):
    entry = endpoints_entry("org/ckpt", "https://x.modal.run/v1")
    assert entry == {
        "api_model": "openai-api/qwenprobe/org/ckpt",
        "base_url": "https://x.modal.run/v1",
    }
    path = write_endpoints_json(tmp_path / "ep.json", {"planner": entry})
    assert json.loads(path.read_text()) == {"planner": entry}
    write_endpoints_json(path, {"other": entry})
    assert json.loads(path.read_text()) == {"planner": entry, "other": entry}
