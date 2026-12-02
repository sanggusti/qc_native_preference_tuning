"""No-network tests for translate_benchmark with a stub Adaption client."""

import json

import pytest

from pipeline.datagenerator.translate_benchmark import (
    INSTRUCTION_ROW_ID,
    blueprint_hash,
    build_blueprint,
    build_run_kwargs,
    canonical_row,
    check_run_is_latest,
    checked_item,
    dataset_card,
    dataset_latest_run_id,
    expansion_probe_kwargs,
    index_by_id,
    instruction_blueprint,
    missing_numerals,
    missing_upload_rows,
    normalize_numeral_format,
    probe_language_expansion,
    regen_blueprint,
    require_ids,
    require_no_clobber,
    select_train_indices,
    source_id_for,
    split_output_path,
    training_pair,
    translated_completion,
    translator_version,
    verify_instruction,
    verify_row_survival,
    wait_until_ready,
)
from src.utils.registry import load_entry


class _Status:
    def __init__(self, row_count=None, status="ready", message=""):
        self.row_count = row_count
        self.status = status
        self.error_data = type("E", (), {"message": message})()


class _Page:
    def __init__(self, items):
        self.items = items

    def _get_page_items(self):
        return self.items


class _Pager:
    def __init__(self, pages):
        self.pages = pages

    def iter_pages(self):
        return iter(self.pages)


class _Datasets:
    def __init__(self, statuses=None, reject=(), listed=None):
        self.statuses = list(statuses or [_Status(row_count=10)])
        self.reject = set(reject)
        self.run_calls = []
        self.listed = listed or []

    def run(self, dataset_id, **kwargs):
        self.run_calls.append((dataset_id, kwargs))
        expansion = kwargs.get("language_expansion")
        if expansion and expansion["languages"][0] in self.reject:
            raise RuntimeError("400 unknown language")
        return {"ok": True}

    def get_status(self, dataset_id):
        return self.statuses.pop(0) if len(self.statuses) > 1 else self.statuses[0]

    def list(self):
        return _Pager([_Page(self.listed)])


class _Client:
    def __init__(self, datasets):
        self.datasets = datasets


def _translation():
    return {
        "recipes": {"prompt_rephrase": False, "deduplication": False, "reasoning_traces": False},
        "length": None,
        "hallucination_mitigation": False,
        "safety_categories": [],
    }


def test_build_blueprint_substitutes_language_and_register():
    text = build_blueprint(load_entry("benchmark", "gsm8k"), load_entry("language", "jv"))
    assert "Javanese" in text
    assert "{language}" not in text and "{register_instruction}" not in text
    assert len(blueprint_hash(text)) == 16


def test_select_train_indices_deterministic_and_shared():
    first = select_train_indices(7473, 1000, 47)
    assert first == select_train_indices(7473, 1000, 47)
    assert first == sorted(first) and len(set(first)) == 1000
    with pytest.raises(ValueError, match="exceeds source size"):
        select_train_indices(10, 1000, 47)


def test_source_id_prefers_id_column():
    assert source_id_for("gsm8k", "train", {"id": "abc"}, 3) == "abc"
    assert source_id_for("gsm8k", "train", {"question": "q"}, 3) == "gsm8k-train-00003"


def test_build_run_kwargs_pins_series_settings():
    kwargs = build_run_kwargs(_translation(), "bp", {"prompt": "q", "completion": "a"}, None, "k")
    assert kwargs["recipe_specification"] == {
        "recipes": {"prompt_rephrase": False, "deduplication": False, "reasoning_traces": False}
    }
    assert kwargs["brand_controls"] == {
        "blueprint": "bp", "hallucination_mitigation": False, "safety_categories": []
    }
    assert kwargs["job_specification"] == {"idempotency_key": "k"}
    assert kwargs["training_type"] == "instruction_dataset"
    assert "idempotency_key" not in kwargs
    assert kwargs["language_expansion"] is None


def test_build_run_kwargs_sets_length_and_max_rows_when_configured():
    translation = _translation()
    translation["length"] = "concise"
    kwargs = build_run_kwargs(translation, "bp", {}, 20, "k")
    assert kwargs["brand_controls"]["length"] == "concise"
    assert kwargs["job_specification"]["max_rows"] == 20.0


def test_expansion_probe_kwargs_shape():
    assert expansion_probe_kwargs("jv") == {
        "type": "translate", "languages": ["jv"], "sample_rate": 1.0
    }


def test_probe_records_accepted_and_rejected_without_calling_for_639_3_only():
    client = _Client(_Datasets(reject=("xx",)))
    results = probe_language_expansion(client, "ds", {"prompt": "q"}, ["en", "jv", "min", "ace"])
    assert results["en"]["accepted"] and results["jv"]["accepted"]
    assert results["min"] == {"accepted": False, "detail": "no ISO 639-1 code"}
    assert results["ace"]["accepted"] is False
    probed = [call[1]["language_expansion"]["languages"][0] for call in client.datasets.run_calls]
    assert probed == ["en", "jv"]


def test_probe_records_api_rejection():
    client = _Client(_Datasets())
    client.datasets.run = lambda dataset_id, **kwargs: (_ for _ in ()).throw(RuntimeError("400 nope"))
    results = probe_language_expansion(client, "ds", {}, ["en"])
    assert results["en"] == {"accepted": False, "detail": "400 nope"}


def test_wait_until_ready_polls_row_count_and_fails_loudly():
    client = _Client(_Datasets([_Status(), _Status(row_count=5)]))
    wait_until_ready(client, "ds", sleep_fn=lambda s: None)
    failing = _Client(_Datasets([_Status(status="failed", message="boom")]))
    with pytest.raises(RuntimeError, match="boom"):
        wait_until_ready(failing, "ds", sleep_fn=lambda s: None)
    hanging = _Client(_Datasets([_Status()]))
    with pytest.raises(TimeoutError):
        wait_until_ready(hanging, "ds", timeout=0, sleep_fn=lambda s: None)


def test_translated_completion_reads_enhanced_column():
    assert translated_completion({"enhanced_completion": "c"}) == "c"
    with pytest.raises(KeyError, match="enhanced_completion"):
        translated_completion({"question": "p"})
    with pytest.raises(KeyError, match="enhanced_completion"):
        translated_completion({"enhanced_completion": None})


def test_verify_row_survival_equal_only():
    verify_row_survival(10, 10)
    with pytest.raises(ValueError, match="re-run"):
        verify_row_survival(9, 10)


def test_verify_instruction_requires_markers():
    verify_instruction("Do x.\nANSWER: 1", "numeric_match")
    verify_instruction("Q {question} C {choices}\nANSWER: B", "choice")
    with pytest.raises(ValueError, match="ANSWER"):
        verify_instruction("Do x.", "numeric_match")
    with pytest.raises(ValueError, match="question"):
        verify_instruction("Q?\nANSWER: B", "choice")


def test_index_by_id_and_require_ids_join_on_upload_id():
    rows = [
        {"id": "s-2", "enhanced_completion": "b"},
        {"id": INSTRUCTION_ROW_ID, "enhanced_completion": "Do x.\nANSWER: 1"},
        {"id": "s-1", "enhanced_completion": "a"},
    ]
    indexed = index_by_id(rows)
    assert indexed == {"s-2": "b", INSTRUCTION_ROW_ID: "Do x.\nANSWER: 1", "s-1": "a"}
    require_ids(indexed, expected=["s-1", "s-2", INSTRUCTION_ROW_ID])
    with pytest.raises(ValueError, match="s-9"):
        require_ids(indexed, expected=["s-9"])


def test_canonical_row_numeric_and_choice():
    numeric = canonical_row(
        {}, "pitakon", "jawaban #### 7", "T", "TE", "q_en", "a_en",
        "jv", "ngoko", "hash", "tr", "numeric_match", "s-1",
    )
    assert numeric["target"] == "7" and numeric["id"] == "s-1"
    assert numeric["language"] == "jv" and "choices" not in numeric
    with pytest.raises(ValueError, match="####"):
        canonical_row(
            {}, "p", "no number here", "T", "TE", "q", "a",
            "jv", "ngoko", "h", "tr", "numeric_match", "s-1",
        )
    choice = canonical_row(
        {"choices": ["a", "b", "c", "d"], "answer": ["b"]},
        "pitakon", json.dumps(["a", "b", "c", "d"]), "T", "TE", "q_en", "a_en",
        "jv", "ngoko", "hash", "tr", "choice", "s-2",
    )
    assert choice["target"] == "B" and choice["choices"] == ["a", "b", "c", "d"]
    with pytest.raises(ValueError, match="unknown scorer"):
        canonical_row({}, "p", "c", "T", "TE", "q", "a", "jv", "n", "h", "tr", "essay", "s-3")


def test_training_pair_and_card_and_version():
    pair = training_pair("Do x.", "What?", "7")
    assert pair == {"prompt": "Do x.\n\nWhat?", "completion": "7"}
    card = dataset_card("gsm8k", "jv", {"train": 1000}, "ngoko", "bp", {"train": "d1"}, "MIT")
    assert "gsm8k-jv" in card and "pending" in card
    assert translator_version().startswith("adaption-datasets/")


def test_normalize_numeral_format():
    assert normalize_numeral_format("12.000 + 24.000 = 36.000") == "12,000 + 24,000 = 36,000"
    assert normalize_numeral_format("$333.200,00") == "$333,200.00"
    assert normalize_numeral_format("1.234.567") == "1,234,567"
    assert normalize_numeral_format("2,400 and 2.5 and 1,000.00") == "2,400 and 2.5 and 1,000.00"
    assert normalize_numeral_format("no numbers here") == "no numbers here"


def test_missing_upload_rows_diffs_by_id():
    upload = [{"id": "a"}, {"id": "b"}, {"id": "c"}]
    assert missing_upload_rows(upload, [{"id": "a"}, {"id": "b"}, {"id": "c"}]) == []
    assert missing_upload_rows(upload, [{"id": "a"}, {"id": "c"}]) == [{"id": "b"}]


def test_missing_numerals_and_regen_blueprint():
    source = {"question": "It costs 1500.", "answer": "#### 1500"}
    translated = {"question": "Regane 1.500.", "answer": "#### 1.500"}
    assert missing_numerals(source, translated) == ["1500"]
    assert missing_numerals(source, source) == []
    text = regen_blueprint("Base.", ["s-1: numeral_missing ['1500']"])
    assert text.startswith("Base.") and "numeral_missing" in text


def test_checked_item_pass_and_collects_reasons():
    entry = {"scorer": "numeric_match"}
    fields = {"question": "question", "answer": "answer"}
    item = {
        "source_id": "s-1",
        "source_row": {"question": "Budi has 3 apples.", "answer": "3 apples. #### 3"},
    }
    good = {"question": {"s-1": "Budi duwe 3 apel."},
            "answer": {"s-1": "3 apel. #### 3"}}
    record = checked_item(entry, fields, item, good, "Do it. ANSWER: <number>")
    assert record["ok"] and record["prompt"].startswith("Budi")
    bad = {"question": {"s-1": "Budi duwe apel."},
           "answer": {"s-1": "Apel kabeh. #### akeh"}}
    record = checked_item(entry, fields, item, bad, "Do it. ANSWER: <number>")
    assert not record["ok"] and "numeral_missing" in record["reasons"]


def test_instruction_blueprint_pins_markers():
    text = instruction_blueprint("Base.", "numeric_match")
    assert text.startswith("Base.") and "ANSWER:" in text and "<number>" in text
    text = instruction_blueprint("Base.", "choice")
    assert "$LETTER" in text and "{question}" in text and "{choices}" in text
    with pytest.raises(ValueError, match="unknown scorer"):
        instruction_blueprint("Base.", "essay")


def test_latest_run_guard():
    listed = [
        {"dataset_id": "d1", "run_id": "run-new"},
        {"dataset_id": "d2", "run_id": None},
    ]
    client = _Client(_Datasets(listed=listed))
    assert dataset_latest_run_id(client, "d1") == "run-new"
    assert dataset_latest_run_id(client, "d2") is None
    assert dataset_latest_run_id(client, "missing") is None
    check_run_is_latest(client, "d1", "run-new")
    with pytest.raises(RuntimeError, match="not the latest run"):
        check_run_is_latest(client, "d1", "run-old")
    with pytest.raises(RuntimeError, match="not the latest run"):
        check_run_is_latest(client, "missing", "run-old")


def test_split_output_path_suffixes_capped_probes(tmp_path):
    full = split_output_path(tmp_path, "gsm8k", "jv", "test", None)
    assert full == tmp_path / "gsm8k-jv-test.jsonl"
    probe = split_output_path(tmp_path, "gsm8k", "jv", "test", 20)
    assert probe == tmp_path / "gsm8k-jv-test-rows20.jsonl"
    snapshot = split_output_path(tmp_path, "gsm8k", "jv", "train", 20, ".json")
    assert snapshot == tmp_path / "gsm8k-jv-train-rows20.json"


def test_require_no_clobber_refuses_existing_file(tmp_path):
    target = tmp_path / "gsm8k-jv-test.jsonl"
    require_no_clobber(target, False)
    target.write_text("full split")
    with pytest.raises(FileExistsError, match="overwrite=true"):
        require_no_clobber(target, False)
    require_no_clobber(target, True)
