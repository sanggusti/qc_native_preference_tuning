"""No-network tests for translate_solutions with a stub translator seam."""

import pytest

from pipeline.datagenerator.translate_solutions import (
    SOLUTION_PRESERVE_NOTES,
    annotation_digit_literals,
    build_sidecar_row,
    build_solution_blueprint,
    echo_translate_fn,
    join_sidecar,
    load_input_rows,
    openai_translate_fn,
    orchestrate,
    render_solution_prompt,
    resolve_translator,
    sidecar_output_path,
    solution_target_literal,
    verify_solution_structure,
)
from src.utils.registry import load_entry

SOURCE = "Rina has 3 apples and buys 4 more. She has 3 + 4 = <<3+4=7>>7 apples.\n#### 7"


def test_build_solution_blueprint_pins_language_register_and_preservation():
    text = build_solution_blueprint(load_entry("benchmark", "gsm8k"), load_entry("language", "jv"))
    assert "Javanese" in text
    assert "ngoko" in text
    assert "{language}" not in text and "{register_instruction}" not in text
    assert "####" in text and "<<expression=result>>" in text
    assert SOLUTION_PRESERVE_NOTES in text


def test_build_solution_blueprint_carries_each_tier0_register():
    for code, word in [("id", "ragam baku"), ("jv", "ngoko"), ("su", "loma"), ("min", "Minangkabau")]:
        text = build_solution_blueprint(
            load_entry("benchmark", "gsm8k"), load_entry("language", code)
        )
        assert word in text


def test_render_solution_prompt_embeds_blueprint_and_solution():
    prompt = render_solution_prompt("Translate into Javanese.", SOURCE)
    assert prompt.startswith("Translate into Javanese.")
    assert SOURCE in prompt


def test_solution_target_literal_cases():
    assert solution_target_literal(SOURCE) == "7"
    assert solution_target_literal("reasoning\n#### 1174.5") == "1174.5"
    assert solution_target_literal("reasoning\n#### -3") == "-3"
    assert solution_target_literal("no delimiter here") is None
    assert solution_target_literal("trailing ####   ") is None


def test_annotation_digit_literals_in_order():
    assert annotation_digit_literals(SOURCE) == ["3", "4", "7"]
    multi = "12 * 5 = <<12*5=60>>60 then 60 * 2 = <<60*2=120>>120\n#### 120"
    assert annotation_digit_literals(multi) == ["12", "5", "60", "60", "2", "120"]
    assert annotation_digit_literals("no annotations\n#### 1") == []


def test_verify_solution_structure_passes_good_translation():
    translated = "Rina duwe 3 apel lan tuku 4 maneh. Dheweke duwe 3 + 4 = <<3+4=7>>7 apel.\n#### 7"
    assert verify_solution_structure(SOURCE, translated) == (True, [])


def test_verify_solution_structure_target_cases():
    ok, reasons = verify_solution_structure(SOURCE, SOURCE.replace("#### 7", "#### 8"))
    assert not ok and reasons == ["target_changed"]
    ok, reasons = verify_solution_structure(SOURCE, SOURCE.replace("#### 7", "no delimiter"))
    assert not ok and "delimiter_missing" in reasons
    ok, reasons = verify_solution_structure("no target here", "no target here")
    assert not ok and "source_has_no_target" in reasons


def test_verify_solution_structure_annotation_cases():
    paraphrased = SOURCE.replace("<<3+4=7>>", "<<three plus four=seven>>")
    ok, reasons = verify_solution_structure(SOURCE, paraphrased)
    assert not ok and "annotation_changed" in reasons
    relocalized = SOURCE.replace("<<3+4=7>>", "<<3+4=7,0>>")
    ok, reasons = verify_solution_structure(SOURCE, relocalized)
    assert not ok and "annotation_changed" in reasons
    reordered = "12 * 5 = <<60*2=120>>x then <<12*5=60>>y\n#### 120"
    ok, reasons = verify_solution_structure(
        "12 * 5 = <<12*5=60>>60 then 60 * 2 = <<60*2=120>>120\n#### 120", reordered
    )
    assert not ok and "annotation_changed" in reasons


def test_verify_solution_structure_numeral_cases():
    spelled_out = SOURCE.replace("4", "four")
    ok, reasons = verify_solution_structure(SOURCE, spelled_out)
    assert not ok and "numeral_missing" in reasons and "annotation_changed" in reasons
    localized = "The tank holds 1.500 liters. <<1500-325.5=1174.5>>1174,5 remain.\n#### 1174,5"
    source = "The tank holds 1,500 liters. <<1500-325.5=1174.5>>1174.5 remain.\n#### 1174.5"
    ok, reasons = verify_solution_structure(source, localized)
    assert not ok and "numeral_missing" in reasons and "target_changed" in reasons


def test_echo_translate_fn_returns_embedded_solution():
    prompt = render_solution_prompt("bp", SOURCE)
    assert echo_translate_fn()([prompt, "plain passthrough"]) == [SOURCE, "plain passthrough"]


def test_orchestrate_happy_path_builds_sidecar_rows():
    rows = [{"source_id": "s-1", "answer_en": SOURCE}]
    sidecar, report = orchestrate(
        rows, "bp", echo_translate_fn(), "fake/echo", "jv", "ngoko", "hash"
    )
    assert report == {
        "n_rows": 1, "n_ok": 1, "failures": {},
        "translator_version": "fake/echo", "blueprint_hash": "hash",
    }
    assert sidecar == [
        {"id": "s-1", "answer": SOURCE, "answer_en": SOURCE, "language": "jv",
         "register": "ngoko", "blueprint_hash": "hash", "translator_version": "fake/echo"}
    ]


def test_orchestrate_collects_failures_per_id():
    rows = [
        {"source_id": "s-1", "answer_en": SOURCE},
        {"source_id": "s-2", "answer_en": SOURCE},
    ]
    bad = SOURCE.replace("#### 7", "#### 8")
    sidecar, report = orchestrate(
        rows, "bp", lambda prompts: [SOURCE, bad], "fake/echo", "jv", "ngoko", "hash"
    )
    assert report["n_rows"] == 2 and report["n_ok"] == 1
    assert report["failures"] == {"s-2": ["target_changed"]}
    assert [row["id"] for row in sidecar] == ["s-1"]


def test_orchestrate_refuses_short_translator_output():
    rows = [{"source_id": "s-1", "answer_en": SOURCE}]
    with pytest.raises(ValueError, match="re-run"):
        orchestrate(rows, "bp", lambda prompts: [], "fake/echo", "jv", "ngoko", "hash")


def test_build_sidecar_row_schema():
    row = build_sidecar_row("s-1", SOURCE, "T", "min", "standard", "h", "v")
    assert row == {
        "id": "s-1", "answer": "T", "answer_en": SOURCE, "language": "min",
        "register": "standard", "blueprint_hash": "h", "translator_version": "v",
    }


def test_join_sidecar_attaches_without_mutating():
    train = [{"id": "s-1", "question": "q", "target": "7"}]
    joined = join_sidecar(train, {"s-1": SOURCE})
    assert joined == [{"id": "s-1", "question": "q", "target": "7", "answer": SOURCE}]
    assert "answer" not in train[0]
    with pytest.raises(ValueError, match="s-9"):
        join_sidecar([{"id": "s-9"}], {"s-1": SOURCE})
    with pytest.raises(ValueError, match="unknown ids"):
        join_sidecar([{"id": "s-1"}], {"s-1": SOURCE, "s-2": SOURCE})


def test_load_input_rows_from_jsonl_and_rejects_bad_config(tmp_path):
    path = tmp_path / "in.jsonl"
    path.write_text('{"id": "s-1", "answer_en": "a"}\n\n{"id": "s-2", "answer_en": "b"}\n')
    assert load_input_rows(str(path), None, "train") == [
        {"source_id": "s-1", "answer_en": "a"}, {"source_id": "s-2", "answer_en": "b"}
    ]
    with pytest.raises(ValueError, match="exactly one"):
        load_input_rows(str(path), "repo", "train")
    with pytest.raises(ValueError, match="exactly one"):
        load_input_rows(None, None, "train")
    missing = tmp_path / "missing.jsonl"
    missing.write_text('{"id": "s-1", "question": "q"}\n')
    with pytest.raises(KeyError, match="answer_en"):
        load_input_rows(str(missing), None, "train")


def test_load_input_rows_reads_the_train_fixture():
    rows = load_input_rows("tests/fixtures/gsm8k_train_sample.jsonl", None, "train")
    assert [row["source_id"] for row in rows] == [
        "gsm8k-train-00001", "gsm8k-train-00002", "gsm8k-train-00003"
    ]
    assert all("####" in row["answer_en"] and "<<" in row["answer_en"] for row in rows)


def test_sidecar_output_path_suffixes_capped_probes(tmp_path):
    full = sidecar_output_path(tmp_path, "gsm8k", "jv", None)
    assert full == tmp_path / "gsm8k-jv-train-solutions.jsonl"
    probe = sidecar_output_path(tmp_path, "gsm8k", "jv", 20)
    assert probe == tmp_path / "gsm8k-jv-train-solutions-rows20.jsonl"


def test_resolve_translator_fake_and_unknown():
    fn, version = resolve_translator("fake", "m", None, 2048, "L40S", 7200)
    assert version == "fake/echo"
    assert fn([render_solution_prompt("bp", SOURCE)]) == [SOURCE]
    with pytest.raises(ValueError, match="unknown translator"):
        resolve_translator("adaption", "m", None, 2048, "L40S", 7200)


def test_openai_translate_fn_needs_base_url_for_hub_ids():
    with pytest.raises(ValueError, match="translate_base_url"):
        openai_translate_fn("google/gemma-4-12B-it", None)
    assert callable(openai_translate_fn("google/gemma-4-12B-it", "http://endpoint:8000/v1"))
