"""No-network tests for the eval sweep: filters, smoke gate, argv, export."""

import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from pipeline.evals.run_cells import (
    cell_argv,
    cell_done,
    cell_log_dir,
    check_endpoints_covered,
    endpoint_env,
    export_cell_results,
    filter_cells,
    load_endpoints,
    load_lid_fn,
    newest_log,
    order_cells_checkpoint_first,
    override_model_argv,
    run_name_for,
    sanitize_snapshot_file,
    should_abort_checkpoint,
    smoke_gate,
    smoke_samples,
    split_lid_spec,
)
from pipeline.evals.serve_modal import (
    _project_root_for,
    build_vllm_command,
    resolve_endpoint,
    resolve_extra_args,
    resolve_gpu,
)
from pipeline.plan import eval_argv
from src.evals.tasks.translated_benchmark import record_to_sample, translated_benchmark
from src.utils.registry import load_series


def _cell(**overrides):
    base = {
        "benchmark": "gsm8k", "eval_language": "jv", "eval_variant": None,
        "condition": "native", "train_language": "jv", "backend": "autoscientist",
        "base_role": "primary", "replicate": 1, "tier": 0,
        "model": "m1", "eval_dataset": "d1",
    }
    base.update(overrides)
    return base


def test_filter_cells_each_dimension():
    cells = [_cell(), _cell(eval_language="id"), _cell(tier=2), _cell(condition="base")]
    assert len(filter_cells(cells, language="jv")) == 3
    assert len(filter_cells(cells, tier=0)) == 3
    assert len(filter_cells(cells, condition="base")) == 1
    assert len(filter_cells(cells, benchmark="medqa")) == 0
    assert len(filter_cells(cells, base="primary")) == 4
    assert len(filter_cells(cells, replicate=1)) == 4
    assert len(filter_cells(cells, replicate=2)) == 0
    assert len(filter_cells(cells, train_language="jv")) == 4
    assert len(filter_cells(cells, train_language="en")) == 0


def test_lid_spec_none_local_and_repo_forms():
    assert load_lid_fn(None) == (None, None)
    assert split_lid_spec("/x/model.ftz") == (None, "/x/model.ftz", None)
    assert split_lid_spec("repo/model:file.ftz") == ("repo/model", "file.ftz", None)

    seen = {}

    class FakeLid:
        def __init__(self, path):
            seen["path"] = path

        def label(self, texts):
            return [("eng_Latn", 0.9) for _ in texts]

    fn, revision = load_lid_fn("/x/model.ftz", loader=FakeLid)
    assert seen["path"] == "/x/model.ftz"
    assert revision is None
    assert fn(["hi"]) == [("eng_Latn", 0.9)]
    with pytest.warns(UserWarning, match="no @revision pin"):
        fn, revision = load_lid_fn(
            "repo/model:file.ftz",
            downloader=lambda repo, allow_patterns: "/snap/abc123",
            loader=FakeLid,
        )
    assert seen["path"] == "/snap/abc123/file.ftz"
    assert revision == "abc123"


def test_lid_spec_revision_pin(recwarn):
    assert split_lid_spec("repo/model:file.ftz@e9592e0a") == (
        "repo/model", "file.ftz", "e9592e0a",
    )
    assert split_lid_spec("repo/model:f@v2.ftz@abc123") == (
        "repo/model", "f@v2.ftz", "abc123",
    )
    assert split_lid_spec("repo/model:file.ftz@  abc123 ") == (
        "repo/model", "file.ftz", "abc123",
    )
    assert split_lid_spec("/x/m@del.ftz") == (None, "/x/m@del.ftz", None)
    with pytest.raises(ValueError, match="empty revision pin"):
        split_lid_spec("repo/model:file.ftz@")

    seen = {}

    def downloader(repo, allow_patterns, revision):
        seen.update(repo=repo, allow_patterns=allow_patterns, revision=revision)
        return "/snap/e9592e0a"

    paths = []

    class FakeLid:
        def __init__(self, path):
            paths.append(path)

        def label(self, texts):
            return [("eng_Latn", 0.9) for _ in texts]

    fn, revision = load_lid_fn(
        "repo/model:file.ftz@e9592e0a", downloader=downloader, loader=FakeLid,
    )
    assert paths == ["/snap/e9592e0a/file.ftz"]
    assert not [w for w in recwarn.list if "no @revision pin" in str(w.message)]
    assert seen == {
        "repo": "repo/model", "allow_patterns": ["file.ftz"], "revision": "e9592e0a",
    }
    assert revision == "e9592e0a"
    assert fn(["hi"]) == [("eng_Latn", 0.9)]


def test_lid_snapshot_escape_rejected():
    assert sanitize_snapshot_file("sub/file.ftz") == "sub/file.ftz"
    assert sanitize_snapshot_file("/file.ftz") == "file.ftz"
    for bad in ("", "..", "../x.ftz", "a/../../x.ftz"):
        with pytest.raises(ValueError, match="escapes the snapshot"):
            sanitize_snapshot_file(bad)


def test_filter_replicate_coerces_int():
    cells = [
        {"tier": 0, "benchmark": "gsm8k", "eval_language": "en",
         "condition": "native", "base_role": "primary", "replicate": 1}
    ]
    assert len(filter_cells(cells, replicate="1")) == 1


def test_order_cells_groups_models_with_en_id_first():
    cells = [
        _cell(model="m2", eval_language="su"),
        _cell(model="m1", eval_language="jv"),
        _cell(model="m1", eval_language="en"),
        _cell(model="m1", eval_language="id"),
    ]
    ordered = order_cells_checkpoint_first(cells)
    assert [c["model"] for c in ordered] == ["m1", "m1", "m1", "m2"]
    assert [c["eval_language"] for c in ordered[:3]] == ["en", "id", "jv"]


def test_should_abort_checkpoint_only_when_en_and_id_fail():
    assert should_abort_checkpoint({"en": False, "id": False})
    assert not should_abort_checkpoint({"en": True, "id": False})
    assert not should_abort_checkpoint({"en": False})


def test_smoke_gate_parsed_answers_and_choice_lines():
    good = [{"score": 1, "scored": True, "completion": "x\nANSWER: 7"},
            {"score": 0, "scored": True, "completion": "y"}]
    passes, diag = smoke_gate(good, "numeric_match")
    assert passes and diag["accuracy"] == 0.5
    passes, _ = smoke_gate(good, "choice")
    assert passes
    zero = [{"score": 0, "scored": True, "completion": "nothing parsed here"}]
    assert not smoke_gate(zero, "numeric_match")[0]
    assert not smoke_gate([], "numeric_match")[0]
    assert not smoke_gate([], "choice")[0]


def test_smoke_gate_choice_passes_scorable_zero_rejects_unparsed():
    scored_zero = [{"score": 0.0, "scored": True, "completion": "Pilihan C"}]
    passes, diag = smoke_gate(scored_zero, "choice")
    assert passes and diag["scored"] == 1
    unparsed = [{"score": 0.0, "scored": False, "completion": ""}]
    assert not smoke_gate(unparsed, "choice")[0]
    mixed = [{"score": 1.0, "scored": True, "completion": "B"},
             {"score": 0.0, "scored": False, "completion": ""}]
    assert not smoke_gate(mixed, "choice")[0]


def test_cell_log_dir_unique_per_cell():
    series = load_series("s01_language_medium")
    first = cell_log_dir("logs", series["series"], _cell())
    regressed = cell_log_dir(
        "logs", series["series"],
        _cell(condition="regression", eval_language="en", train_language="jv"),
    )
    assert regressed == "logs/s01_language_medium/gsm8k/en/regression-jv/primary-r1"
    regressed_kto = cell_log_dir(
        "logs", series["series"],
        _cell(condition="regression_kto", eval_language="en", train_language="su"),
    )
    assert regressed_kto == "logs/s01_language_medium/gsm8k/en/regression_kto-su/primary-r1"
    second = cell_log_dir("logs", series["series"], _cell(replicate=2))
    third = cell_log_dir("logs", series["series"], _cell(eval_variant="rt"))
    assert len({first, second, third}) == 3
    assert first == "logs/s01_language_medium/gsm8k/jv/native/primary-r1"


def test_cell_argv_matches_planner_plus_log_dir_and_limit():
    series = load_series("s01_language_medium")
    cell = _cell()
    pins = {"d1": {"test": "0" * 40}}
    argv = cell_argv(series, cell, "logs/cell", limit=20, pins=pins)
    assert argv[:2] == ["uv", "run"]
    assert argv[2 : 2 + len(eval_argv(series, cell, pins))] == eval_argv(series, cell, pins)
    assert "--log-dir" in argv and "logs/cell" in argv
    assert argv[-2:] == ["--limit", "20"]
    assert " ".join(argv).count("--model ") == 1
    assert cell_argv(series, cell, "logs/cell", pins=pins) == [
        arg for arg in cell_argv(series, cell, "logs/cell", max_connections=None, pins=pins)
    ]
    assert cell_argv(series, cell, "logs/cell", max_connections=60, pins=pins)[-2:] == [
        "--max-connections", "60",
    ]


def test_resolve_endpoint_exact_single_default_and_missing():
    multi = {"m1": {"base_url": "u1"}, "m2": {"base_url": "u2"}}
    assert resolve_endpoint("m1", multi)["base_url"] == "u1"
    single = {"m1": {"base_url": "u1"}}
    assert resolve_endpoint("anything", single)["base_url"] == "u1"
    try:
        resolve_endpoint("zzz", multi)
    except ValueError as exc:
        assert "no endpoint" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_build_vllm_command_shape():
    cmd = build_vllm_command("org/model", 8000)
    assert cmd[:4] == ["vllm", "serve", "org/model", "--host"]
    assert "--trust-remote-code" in cmd


def test_resolve_extra_args_default_empty_and_split(monkeypatch):
    monkeypatch.delenv("QC_SERVE_EXTRA_ARGS", raising=False)
    assert resolve_extra_args() == ()
    assert build_vllm_command("org/model", 8000) == build_vllm_command(
        "org/model", 8000, resolve_extra_args()
    )
    monkeypatch.setenv("QC_SERVE_EXTRA_ARGS", "--quantization fp8 --foo 'a b'")
    assert resolve_extra_args() == ("--quantization", "fp8", "--foo", "a b")
    cmd = build_vllm_command("org/model", 8000, resolve_extra_args())
    assert cmd[-4:] == ["--quantization", "fp8", "--foo", "a b"]


def test_project_root_for_handles_flat_modal_mount(tmp_path):
    nested = tmp_path / "a" / "b" / "c.py"
    nested.parent.mkdir(parents=True)
    nested.write_text("x", encoding="utf-8")
    assert _project_root_for(nested) == tmp_path
    assert _project_root_for(Path("/root/serve_modal.py")) == Path("/root")


def test_export_cell_results_from_fake_log(monkeypatch):
    def fake_sample(score, completion, source_id):
        return SimpleNamespace(
            scores={"match": SimpleNamespace(value=score)},
            output=SimpleNamespace(completion=completion),
            metadata={"source_id": source_id},
        )

    fake_log = SimpleNamespace(samples=[
        fake_sample("C", "reasoning here\nANSWER: 7", "s-1"),
        fake_sample("I", "no answer", "s-2"),
    ])
    import inspect_ai.log

    monkeypatch.setattr(inspect_ai.log, "read_eval_log", lambda path: fake_log)
    result = export_cell_results(
        "fake.json", 2048, lid_fn=lambda texts: [("jav_Latn", 0.9) for _ in texts]
    )
    assert result["n"] == 2
    assert result["accuracy"]["match"] == 0.5
    assert result["samples"][0]["source_id"] == "s-1"
    assert result["samples"][0]["lid_label"] == "jav_Latn"
    assert result["samples"][0]["cap_hit_approx"] is False


def test_smoke_samples_normalizes_letter_scores(monkeypatch):
    fake_log = SimpleNamespace(samples=[
        SimpleNamespace(
            scores={"match": SimpleNamespace(value="C")},
            output=SimpleNamespace(completion="ok\nANSWER: 1"),
        ),
        SimpleNamespace(
            scores={"match": SimpleNamespace(value="I")},
            output=SimpleNamespace(completion="wrong"),
        ),
    ])
    import inspect_ai.log

    monkeypatch.setattr(inspect_ai.log, "read_eval_log", lambda path: fake_log)
    rows = smoke_samples("fake.json")
    assert [row["score"] for row in rows] == [1.0, 0.0]
    passes, diag = smoke_gate(rows, "numeric_match")
    assert passes and diag["accuracy"] == 0.5


def test_run_name_from_cell_fields():
    assert run_name_for(_cell()) == "eval-gsm8k-jv-native-primary-r1"


def test_instruction_variant_reads_instruction_en(tmp_path):
    rows = [{
        "id": "s-1", "question": "Q?", "target": "7",
        "instruction": "INSTR", "instruction_en": "INSTR_EN", "language": "jv",
    }]
    path = tmp_path / "rows.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    native = translated_benchmark(benchmark="gsm8k", language="jv", dataset_path=str(path))
    assert native.dataset[0].metadata["instruction"] == "INSTR"
    cot = translated_benchmark(
        benchmark="gsm8k", language="jv", dataset_path=str(path), instruction_variant="english_cot"
    )
    assert cot.dataset[0].metadata["instruction"] == "INSTR_EN"
    assert cot.dataset[0].metadata["instruction_variant"] == "english_cot"
    try:
        record_to_sample(rows[0], None, "german_cot")
    except ValueError as exc:
        assert "unknown instruction_variant" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_override_model_argv_points_at_endpoint():
    argv = ["inspect", "eval", "task.py", "--model", "hf/foo", "-T", "language=jv"]
    out = override_model_argv(argv, "openai-api/modal/google/gemma-3-4b-it")
    assert out[4] == "openai-api/modal/google/gemma-3-4b-it"
    assert argv[4] == "hf/foo"


def test_newest_log_skips_markers(tmp_path):
    (tmp_path / "export.json").write_text("{}", encoding="utf-8")
    old = tmp_path / "2024-eval.json"
    old.write_text("{}", encoding="utf-8")
    new = tmp_path / "2025-eval.json"
    new.write_text("{}", encoding="utf-8")
    past = time.time() - 100
    os.utime(old, (past, past))
    assert newest_log(str(tmp_path)) == str(new)
    assert not cell_done(str(tmp_path))
    (tmp_path / "completed.json").write_text("{}", encoding="utf-8")
    assert cell_done(str(tmp_path))


def test_newest_log_prefers_most_samples_over_mtime(tmp_path, monkeypatch):
    import inspect_ai.log

    partial = tmp_path / "partial.eval"
    partial.write_text("{}", encoding="utf-8")
    full = tmp_path / "full.eval"
    full.write_text("{}", encoding="utf-8")
    past = time.time() - 100
    os.utime(full, (past, past))

    def fake_read(path):
        count = 20 if path.endswith("partial.eval") else 1319
        return SimpleNamespace(samples=[SimpleNamespace()] * count)

    monkeypatch.setattr(inspect_ai.log, "read_eval_log", fake_read)
    assert newest_log(str(tmp_path)) == str(full)


def test_load_endpoints_empty_and_file(tmp_path):
    assert load_endpoints(None) == {}
    path = tmp_path / "endpoints.json"
    path.write_text(json.dumps({"m1": {"api_model": "openai-api/modal/m1"}}), encoding="utf-8")
    assert load_endpoints(str(path)) == {"m1": {"api_model": "openai-api/modal/m1"}}


def test_check_endpoints_covered_resolves_and_fails_loud():
    import pytest

    cells = [_cell(model="m1"), _cell(model="m2")]
    endpoints = {
        "m1": {"api_model": "openai-api/modal/m1", "base_url": "u"},
        "m2": {"api_model": "openai-api/modal/m2"},
    }
    assert check_endpoints_covered(cells, endpoints) == {
        "m1": "openai-api/modal/m1", "m2": "openai-api/modal/m2",
    }
    with pytest.raises(ValueError, match="no endpoint.*m2"):
        check_endpoints_covered(cells, {"m1": endpoints["m1"]})
    with pytest.raises(ValueError, match="lacks api_model"):
        check_endpoints_covered(
            [_cell(model="m1")], {"m1": {"base_url": "u", "served_name": "x"}})


def test_endpoint_env_derives_service_vars():
    env = endpoint_env("openai-api/modal/google/gemma-3-4b-it", "https://srv/v1")
    assert env == {"MODAL_API_KEY": "EMPTY", "MODAL_BASE_URL": "https://srv/v1"}
    env = endpoint_env("openai-api/my-svc/m", "https://srv/v1", api_key="k")
    assert env == {"MY_SVC_API_KEY": "k", "MY_SVC_BASE_URL": "https://srv/v1"}
    assert endpoint_env("openai-api/modal/m", None) == {"MODAL_API_KEY": "EMPTY"}
    assert endpoint_env("hf/org-model", "https://x") == {"OPENAI_BASE_URL": "https://x"}
    assert endpoint_env("hf/org-model", None) == {}


def test_resolve_gpu_env_override_or_default(monkeypatch):
    monkeypatch.delenv("QC_SERVE_GPU", raising=False)
    assert resolve_gpu() == "A10G"
    monkeypatch.setenv("QC_SERVE_GPU", "L40S")
    assert resolve_gpu() == "L40S"


def test_tunnel_url_resolves_deployed_app():
    """Live: the tunnel URL resolves (skips without Modal creds/app)."""
    import pytest

    try:
        import modal
    except ImportError:
        pytest.skip("modal not installed")
    from pipeline.evals.serve_modal import tunnel_url

    try:
        url = tunnel_url()
    except modal.exception.NotFoundError:
        pytest.skip("eval app not deployed")
    except modal.exception.AuthError:
        pytest.skip("Modal credentials absent")
    assert url.startswith("https://")
    assert "?" not in url
