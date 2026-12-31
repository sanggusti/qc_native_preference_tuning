"""No-network tests for RFT sampling with stub samplers."""

import pytest

from pipeline.datagenerator.rft_sample import (
    build_pair_row,
    default_rft_repo,
    load_input_rows,
    orchestrate,
    render_rft_prompt,
    rft_output_path,
    rft_version,
    select_pair,
    select_traces,
    trace_correct,
    validate_rows,
)


def test_render_rft_prompt_joins_instruction_and_question():
    assert render_rft_prompt("I", "Q") == "I\n\nQ"


def test_trace_correct_uses_numeric_end_match():
    assert trace_correct("work\nANSWER: 18", "18")
    assert trace_correct(" trailing 18 ", "18")
    assert not trace_correct("work\nANSWER: 19", "18")
    assert not trace_correct("", "18")


def test_select_traces_keeps_first_correct_distinct():
    traces = ["no", "ok 7", "ok 7", "als 7"]
    assert select_traces(traces, "7", keep_per_row=2) == ["ok 7", "als 7"]
    assert select_traces(traces, "7", keep_per_row=1) == ["ok 7"]
    assert select_traces(["no", "nah"], "7") == []


def test_select_pair_needs_both_sides():
    both = [(0.0, "ends 7"), (0.7, "nah")]
    assert select_pair(both, "7") == ((0.0, "ends 7"), (0.7, "nah"))
    assert select_pair([(0.0, "ends 7"), (0.7, "also 7")], "7") is None
    assert select_pair([(0.0, "nah"), (0.7, "nope")], "7") is None
    assert select_pair([(0.0, ""), (0.7, "ends 7")], "7") is None
    assert select_pair([(0.0, "   "), (0.7, "ends 7")], "7") is None
    assert select_pair([(0.0, ""), (0.7, "ends 7"), (1.0, "nah")], "7") == (
        (0.7, "ends 7"), (1.0, "nah"),
    )


def test_build_pair_row_validates_sides():
    row = build_pair_row("s-1", "min", "source", "7", "ends 7", "nah", 0.0, 0.7, "rft", "v")
    assert row["id"] == "s-1" and row["chosen"] == "ends 7"
    assert row["rejected"] == "nah" and row["target"] == "7"
    assert row["temp_chosen"] == 0.0 and row["temp_rejected"] == 0.7
    assert sorted(row) == [
        "blueprint_hash", "chosen", "id", "language", "register",
        "rejected", "target", "temp_chosen", "temp_rejected",
        "translator_version",
    ]
    with pytest.raises(ValueError, match="rejected"):
        build_pair_row("s-1", "min", "source", "7", "ends 7", "", 0.0, 0.7, "rft", "v")
    with pytest.raises(ValueError, match="rejected"):
        build_pair_row("s-1", "min", "source", "7", "ends 7", "   ", 0.0, 0.7, "rft", "v")
    with pytest.raises(ValueError, match="rejected"):
        build_pair_row("s-1", "min", "source", "7", "ends 7", "also 7", 0.0, 0.7, "rft", "v")
    with pytest.raises(ValueError, match="chosen"):
        build_pair_row("s-1", "min", "source", "7", "nah", "nope", 0.0, 0.7, "rft", "v")


def test_orchestrate_pairs_mode_keeps_pairs_only(tmp_path):
    from pipeline.datagenerator.translate_solutions import load_partial

    rows = [
        {"source_id": "s-1", "instruction": "I", "question": "Q", "target": "7"},
        {"source_id": "s-2", "instruction": "I", "question": "Q", "target": "8"},
        {"source_id": "s-3", "instruction": "I", "question": "Q", "target": "9"},
    ]
    fns = {
        0.0: lambda prompts: ["ends 7", "ends 8", "nah"],
        0.7: lambda prompts: ["nah", "ends 8", "nope"],
    }
    partial = tmp_path / "p-partial.jsonl"
    sidecar, report = orchestrate(
        rows, fns, 1, "v", "en", "s", "rft", pairs=True, partial_path=partial,
    )
    assert len(sidecar) == 1 and sidecar[0]["id"] == "s-1"
    assert sidecar[0]["rejected"] == "nah"
    assert sidecar[0]["temp_chosen"] == 0.0 and sidecar[0]["temp_rejected"] == 0.7
    assert report["uncovered"] == ["s-2", "s-3"]
    assert report["coverage"] == pytest.approx(1 / 3)
    assert list(load_partial(partial)) == ["s-1"]


def test_pairs_output_path_and_repo_suffix():
    assert rft_output_path("d", "gsm8k", "min", None, True).name == "gsm8k-min-train-rft-pairs.jsonl"
    assert rft_output_path("d", "gsm8k", "min", 2, True).name == "gsm8k-min-train-rft-pairs-rows2.jsonl"
    assert rft_output_path("d", "gsm8k", "min", None).name == "gsm8k-min-train-rft.jsonl"
    assert default_rft_repo("sanggusti/{benchmark}-{language}", "gsm8k", "min", True) == "sanggusti/gsm8k-min-rft-pairs"


def test_rft_version_stamps_pairs_distinctly():
    traces = rft_version("m", [0.0, 0.7])
    pairs = rft_version("m", [0.0, 0.7], True)
    assert traces.startswith("rft/m-") and pairs.startswith("rft-pairs/m-")
    assert traces != pairs


def test_orchestrate_tolerates_null_register():
    rows = [{"source_id": "s-1", "instruction": "I", "question": "Q", "target": "7"}]
    sidecar, _ = orchestrate(
        rows, {0.0: lambda prompts: ["ends 7"]}, 1, "v", "en", None, "rft"
    )
    assert sidecar[0]["register"] is None


def test_orchestrate_reports_uncovered_never_fills(tmp_path):
    rows = [
        {"source_id": "s-1", "instruction": "I", "question": "Q", "target": "7"},
        {"source_id": "s-2", "instruction": "I", "question": "Q", "target": "8"},
    ]
    fns = {0.0: lambda prompts: ["ends 7" for _ in prompts]}
    sidecar, report = orchestrate(
        rows, fns, 1, "rft/m-k1", "en", "source", "rft",
        chunk_size=1, partial_path=tmp_path / "p-partial.jsonl",
    )
    assert report["n_ok"] == 1 and report["uncovered"] == ["s-2"]
    assert report["coverage"] == 0.5 and report["n_sampled"] == 2
    assert sidecar[0]["id"] == "s-1" and sidecar[0]["answer"] == "ends 7"


def test_orchestrate_counts_empty_traces():
    rows = [{"source_id": "s-1", "instruction": "I", "question": "Q", "target": "7"}]
    fns = {0.0: lambda prompts: [""], 0.7: lambda prompts: ["ends 7"]}
    sidecar, report = orchestrate(rows, fns, 1, "v", "en", "s", "rft")
    assert report["n_empty"] == 1 and report["n_sampled"] == 2
    assert report["coverage"] == 1.0 and len(sidecar) == 1


def test_orchestrate_aborts_on_all_empty_chunk():
    rows = [{"source_id": "s-1", "instruction": "I", "question": "Q", "target": "7"}]
    fns = {0.0: lambda prompts: [""], 0.7: lambda prompts: [""]}
    with pytest.raises(RuntimeError, match="systemic"):
        orchestrate(rows, fns, 1, "v", "en", "s", "rft")


def test_orchestrate_never_keeps_empty_traces():
    rows = [{"source_id": "s-1", "instruction": "I", "question": "Q", "target": "7"}]
    fns = {0.0: lambda prompts: [""], 0.7: lambda prompts: ["nah"]}
    sidecar, report = orchestrate(rows, fns, 1, "v", "en", "s", "rft")
    assert sidecar == [] and report["uncovered"] == ["s-1"]
    assert report["n_empty"] == 1


def test_orchestrate_n_empty_excludes_seeded_rows():
    rows = [{"source_id": "s-2", "instruction": "I", "question": "Q", "target": "7"}]
    seed = ({"id": "s-1", "answer": "ends 8"},)
    fns = {0.0: lambda prompts: ["ends 7"]}
    _, report = orchestrate(rows, fns, 1, "v", "en", "s", "rft", seed=seed)
    assert report["n_empty"] == 0 and report["n_sampled"] == 1


def test_orchestrate_refuses_empty_rows_and_fns():
    with pytest.raises(ValueError, match="zero rows"):
        orchestrate([], {0.0: lambda prompts: prompts}, 1, "v", "en", "s", "rft")
    rows = [{"source_id": "s-1", "instruction": "I", "question": "Q", "target": "7"}]
    with pytest.raises(ValueError, match="temperature function"):
        orchestrate(rows, {}, 1, "v", "en", "s", "rft")
    with pytest.raises(ValueError, match="chunk_size"):
        orchestrate(rows, {0.0: lambda prompts: prompts}, 1, "v", "en", "s", "rft", chunk_size=0)


def test_load_input_rows_and_validate(tmp_path):
    path = tmp_path / "in.jsonl"
    path.write_text('{"id": "s-1", "instruction": "I", "question": "Q", "target": "7"}\n')
    assert load_input_rows(str(path), None) == [
        {"source_id": "s-1", "instruction": "I", "question": "Q", "target": "7",
         "choices": None}
    ]
    with pytest.raises(ValueError, match="exactly one"):
        load_input_rows(str(path), "repo")
    with pytest.raises(ValueError, match="duplicate id"):
        validate_rows([
            {"source_id": "s-1", "instruction": "I", "question": "Q", "target": "7"},
            {"source_id": "s-1", "instruction": "I", "question": "Q", "target": "7"},
        ])
    with pytest.raises(ValueError, match="empty target"):
        validate_rows([{"source_id": "s-1", "instruction": "I", "question": "Q", "target": " "}])


def test_rft_paths_and_repo():
    assert rft_output_path("/tmp/x", "gsm8k", "jv", None).name == "gsm8k-jv-train-rft.jsonl"
    assert rft_output_path("/tmp/x", "gsm8k", "jv", 20).name == "gsm8k-jv-train-rft-rows20.jsonl"
    assert default_rft_repo("sanggusti/{benchmark}-{language}", "gsm8k", "jv") == "sanggusti/gsm8k-jv-rft"


def test_fixture_loads_and_verifies():
    rows = load_input_rows("tests/fixtures/gsm8k_rft_sample.jsonl", None)
    assert len(rows) == 3
    validate_rows(rows)


def test_rft_version_round_suffix():
    base = rft_version("M", [0.0, 0.7, 1.0])
    assert rft_version("M", [0.0, 0.7, 1.0], sample_round=1) == base
    assert rft_version("M", [0.0, 0.7, 1.0], sample_round=2) == base + "-r2"
    assert rft_version("M", [0.0], pairs=True).startswith("rft-pairs/")
