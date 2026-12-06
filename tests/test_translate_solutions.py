"""No-network tests for translate_solutions with stub translator seams."""

import sys
import types

import pytest

from pipeline.datagenerator.translate_solutions import (
    SOLUTION_PRESERVE_NOTES,
    TruncationError,
    annotation_signed_literals,
    apply_fixes,
    build_sidecar_row,
    build_solution_blueprint,
    canonical_numeral,
    check_partial_freshness,
    default_sidecar_repo,
    echo_translate_fn,
    join_sidecar,
    load_fixes,
    load_input_rows,
    load_partial,
    openai_translate_fn,
    orchestrate,
    prose_numeral_multiset,
    push_sidecar,
    render_solution_prompt,
    resolve_translator,
    sidecar_output_path,
    validate_source_rows,
    verify_batch,
    verify_solution_structure,
    write_jsonl_atomic,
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


def test_canonical_numeral_strips_commas_only():
    assert canonical_numeral("1,500") == "1500"
    assert canonical_numeral("1500") == "1500"
    assert canonical_numeral("2.5") == "2.5"
    assert canonical_numeral("1.500") == "1.500"


def test_annotation_signed_literals_in_order_with_signs():
    assert annotation_signed_literals(SOURCE) == ["3", "4", "7"]
    assert annotation_signed_literals("<<10-15=-5>>x\n#### -5") == ["10", "-15", "-5"]
    assert annotation_signed_literals("<<10 - 15 = -5>>x") == ["10", "-15", "-5"]
    multi = "12 * 5 = <<12*5=60>>60 then 60 * 2 = <<60*2=120>>120\n#### 120"
    assert annotation_signed_literals(multi) == ["12", "5", "60", "60", "2", "120"]


def test_prose_numeral_multiset_typo_and_ordinal_tolerant():
    assert prose_numeral_multiset("9for Marco has 2") == prose_numeral_multiset("Marco has 2")
    assert prose_numeral_multiset("score 120") != prose_numeral_multiset("score 120 plus 2")
    assert prose_numeral_multiset("holds 1,500 liters") == {"1500": 1}
    assert prose_numeral_multiset("holds 14, 400 units") == {"14400": 1}
    assert prose_numeral_multiset("costs 5.00, 3 left") == {"5.00": 1, "3": 1}
    assert prose_numeral_multiset("He has 5. 400 came") == {"5": 1, "400": 1}
    assert prose_numeral_multiset("her 6th one") == prose_numeral_multiset("yang ke-6")
    assert prose_numeral_multiset("8th and 12th") == prose_numeral_multiset("ke-8 dan ka-12")
    assert prose_numeral_multiset("lost -5 today") != prose_numeral_multiset("lost 5 today")
    assert prose_numeral_multiset("12 5-minute x") != prose_numeral_multiset("125-minute x")
    assert prose_numeral_multiset("<<1+1=2>>2 and 3\n#### 3") == {"2": 1, "3": 2}
    assert prose_numeral_multiset("First find 5") == prose_numeral_multiset("Pertama cari 5")
    assert prose_numeral_multiset("bottle of vitamin D3") == prose_numeral_multiset(
        "botol vitamin D3 berisi"
    )
    assert prose_numeral_multiset("From 2pm to 4pm") == prose_numeral_multiset(
        "Dari jam 2 sampai jam 4"
    )
    assert prose_numeral_multiset("her Ke-6 one") == prose_numeral_multiset("yang ke-6")
    assert prose_numeral_multiset("rank 6TH") == prose_numeral_multiset("rank 6")
    assert prose_numeral_multiset("costs 5.00, 300 left") == {"5.00": 1, "300": 1}


def test_verify_solution_structure_passes_good_translation():
    translated = "Rina duwe 3 apel lan tuku 4 maneh. Dheweke duwe 3 + 4 = <<3+4=7>>7 apel.\n#### 7"
    assert verify_solution_structure(SOURCE, translated) == (True, [])


def test_verify_solution_structure_tolerates_comma_regrouping():
    source = "The tank holds 1,500 liters. <<1500-325.5=1174.5>>1174.5 remain.\n#### 1174.5"
    obeying = "The tank holds 1500 liters. <<1500-325.5=1174.5>>1174.5 remain.\n#### 1174.5"
    assert verify_solution_structure(source, obeying) == (True, [])


def test_verify_solution_structure_target_cases():
    ok, reasons = verify_solution_structure(SOURCE, SOURCE.replace("#### 7", "#### 8"))
    assert (ok, reasons) == (False, ["target_changed", "prose_digits_changed"])
    ok, reasons = verify_solution_structure(SOURCE, SOURCE.replace("#### 7", "no delimiter"))
    assert (ok, reasons) == (False, ["delimiter_missing", "prose_digits_changed"])
    ok, reasons = verify_solution_structure(SOURCE, SOURCE.replace("#### 7", "#### 7 plus 999"))
    assert (ok, reasons) == (False, ["prose_digits_changed"])
    ok, reasons = verify_solution_structure("no target here", "no target here")
    assert reasons == ["source_has_no_target"] and not ok
    punctuated = SOURCE.replace("#### 7", "#### 7.")
    assert verify_solution_structure(SOURCE, punctuated) == (True, [])


def test_verify_solution_structure_annotation_math_cases():
    paraphrased = SOURCE.replace("<<3+4=7>>", "<<three plus four=seven>>")
    ok, reasons = verify_solution_structure(SOURCE, paraphrased)
    assert (ok, reasons) == (False, ["annotation_invalid"])
    corrupted = SOURCE.replace("<<3+4=7>>", "<<3+4=8>>")
    ok, reasons = verify_solution_structure(SOURCE, corrupted)
    assert (ok, reasons) == (False, ["annotation_invalid"])
    dropped = SOURCE.replace("<<3+4=7>>7", "7")
    ok, reasons = verify_solution_structure(SOURCE, dropped)
    assert (ok, reasons) == (False, ["annotation_missing"])
    reordered = "12 * 5 = <<60*2=120>>60 then 60 * 2 = <<12*5=60>>120\n#### 120"
    ok, reasons = verify_solution_structure(
        "12 * 5 = <<12*5=60>>60 then 60 * 2 = <<60*2=120>>120\n#### 120", reordered
    )
    assert (ok, reasons) == (False, ["annotation_missing"])
    completed = SOURCE.replace("<<3+4=7>>", "<<3+4=7>><<1+1=2>>")
    ok, reasons = verify_solution_structure(SOURCE, completed)
    assert (ok, reasons) == (True, [])


def test_verify_solution_structure_prose_digit_cases():
    dropped = "score 120 plus 2\n#### 2"
    ok, reasons = verify_solution_structure(dropped, "score 120\n#### 2")
    assert (ok, reasons) == (False, ["prose_digits_changed"])
    localized = "The tank holds 1.500 liters. <<1500-325.5=1174.5>>1174,5 remain.\n#### 1174,5"
    source = "The tank holds 1,500 liters. <<1500-325.5=1174.5>>1174.5 remain.\n#### 1174.5"
    ok, reasons = verify_solution_structure(source, localized)
    assert not ok and reasons == ["target_changed", "prose_digits_changed"]
    ordinal = "towards her 6th one because 14 - 5 = <<14-5=9>>9\n#### 9"
    assert verify_solution_structure(
        ordinal, ordinal.replace("6th", "ke-6")
    ) == (True, [])


def test_verify_solution_structure_rejects_literal_smuggling_and_malformed():
    smuggled = SOURCE.replace("<<3+4=7>>", "<<0x3+0x4=7>>")
    ok, reasons = verify_solution_structure(SOURCE, smuggled)
    assert (ok, reasons) == (False, ["annotation_invalid"])
    smuggled_result = SOURCE.replace("<<3+4=7>>", "<<3+4=7e0>>")
    ok, reasons = verify_solution_structure(SOURCE, smuggled_result)
    assert (ok, reasons) == (False, ["annotation_invalid"])
    malformed = SOURCE.replace("<<3+4=7>>", "<<=7>>")
    ok, reasons = verify_solution_structure(SOURCE, malformed)
    assert (ok, reasons) == (False, ["annotation_invalid"])


def test_verify_solution_structure_falls_back_when_math_unparseable():
    source = "weird <<1/0=5>>5 math\n#### 5"
    ok, reasons = verify_solution_structure(source, source)
    assert (ok, reasons) == (False, ["annotation_invalid"])
    dropped = "weird 5 math\n#### 5"
    ok, reasons = verify_solution_structure(source, dropped)
    assert (ok, reasons) == (False, ["annotation_changed"])


def test_echo_translate_fn_returns_embedded_solution():
    prompt = render_solution_prompt("bp", SOURCE)
    assert echo_translate_fn()([prompt, "plain passthrough"]) == [SOURCE, "plain passthrough"]


def test_validate_source_rows_rejects_dupes_and_untargeted():
    validate_source_rows([{"source_id": "s-1", "answer_en": SOURCE}])
    with pytest.raises(ValueError, match="duplicate ids"):
        validate_source_rows([
            {"source_id": "s-1", "answer_en": SOURCE},
            {"source_id": "s-1", "answer_en": SOURCE},
        ])
    with pytest.raises(ValueError, match="without #### target"):
        validate_source_rows([{"source_id": "s-1", "answer_en": "no target"}])


def test_orchestrate_happy_path_builds_sidecar_rows():
    rows = [{"source_id": "s-1", "answer_en": SOURCE}]
    sidecar, report = orchestrate(
        rows, "bp", echo_translate_fn(), "fake/echo", "jv", "ngoko", "hash"
    )
    assert report == {
        "n_rows": 1, "n_ok": 1, "n_regens": 0, "failures": {},
        "translator_version": "fake/echo", "blueprint_hash": "hash",
    }
    assert sidecar == [
        {"id": "s-1", "answer": SOURCE, "answer_en": SOURCE, "language": "jv",
         "register": "ngoko", "blueprint_hash": "hash", "translator_version": "fake/echo"}
    ]


def test_orchestrate_regenerates_failures_once_then_reports():
    rows = [
        {"source_id": "s-1", "answer_en": SOURCE},
        {"source_id": "s-2", "answer_en": SOURCE},
    ]
    bad = SOURCE.replace("#### 7", "#### 8")
    calls = []

    def flaky(prompts):
        calls.append(len(prompts))
        if len(calls) == 1:
            return [SOURCE, bad]
        return [SOURCE for _ in prompts]

    sidecar, report = orchestrate(
        rows, "bp", flaky, "fake/echo", "jv", "ngoko", "hash", chunk_size=50
    )
    assert report["n_ok"] == 2 and report["failures"] == {} and report["n_regens"] == 1
    assert [row["id"] for row in sidecar] == ["s-1", "s-2"]
    assert calls == [2, 1]


def test_orchestrate_chunks_and_persists_partials(tmp_path):
    rows = [{"source_id": f"s-{i}", "answer_en": SOURCE} for i in range(3)]
    partial = tmp_path / "part-partial.jsonl"
    sidecar, report = orchestrate(
        rows, "bp", echo_translate_fn(), "fake/echo", "jv", "ngoko", "hash",
        chunk_size=1, partial_path=partial,
    )
    assert report["n_ok"] == 3
    assert sorted(load_partial(partial)) == ["s-0", "s-1", "s-2"]


def test_orchestrate_refuses_short_translator_output():
    rows = [{"source_id": "s-1", "answer_en": SOURCE}]
    with pytest.raises(ValueError, match="re-run"):
        orchestrate(rows, "bp", lambda prompts: [], "fake/echo", "jv", "ngoko", "hash")


def test_orchestrate_refuses_empty_rows_and_bad_chunks():
    with pytest.raises(ValueError, match="zero rows"):
        orchestrate([], "bp", echo_translate_fn(), "fake/echo", "jv", "ngoko", "hash")
    rows = [{"source_id": "s-1", "answer_en": SOURCE}]
    with pytest.raises(ValueError, match="chunk_size"):
        orchestrate(rows, "bp", echo_translate_fn(), "fake/echo", "jv", "ngoko", "hash",
                    chunk_size=0)


def test_fixes_verified_stamped_and_bound(tmp_path):
    path = tmp_path / "fixes.jsonl"
    path.write_text('{"id": "s-1", "answer": "x"}\n')
    assert load_fixes(str(path)) == {"s-1": "x"}
    assert load_fixes(None) == {}
    fixed = apply_fixes({"s-1": SOURCE}, {"s-1": SOURCE}, "jv", "ngoko", "h", "v")
    assert fixed["s-1"]["translator_version"] == "v+manual"
    assert fixed["s-1"]["answer"] == SOURCE
    with pytest.raises(ValueError, match="unknown id"):
        apply_fixes({"s-9": SOURCE}, {"s-1": SOURCE}, "jv", "ngoko", "h", "v")
    with pytest.raises(ValueError, match="fails preservation"):
        apply_fixes({"s-1": "garbage"}, {"s-1": SOURCE}, "jv", "ngoko", "h", "v")
    check_partial_freshness(fixed, "v", "h")


def test_partial_roundtrip_atomic_freshness_and_corrupt(tmp_path):
    path = tmp_path / "p-partial.jsonl"
    assert load_partial(path) == {}
    rows = [build_sidecar_row("s-1", SOURCE, SOURCE, "jv", "ngoko", "h", "v")]
    write_jsonl_atomic(rows, path)
    assert not (tmp_path / "p-partial.jsonl.tmp").exists()
    assert load_partial(path) == {"s-1": rows[0]}
    check_partial_freshness(load_partial(path), "v", "h")
    with pytest.raises(ValueError, match="not this run"):
        check_partial_freshness(load_partial(path), "other", "h")
    path.write_text("{not json\n")
    with pytest.raises(ValueError, match="corrupt"):
        load_partial(path)
    path.write_text('{"answer": "x"}\n')
    with pytest.raises(ValueError, match="without an id"):
        load_partial(path)


def test_verify_batch_returns_texts_by_id():
    rows = [{"source_id": "s-1", "answer_en": SOURCE}]
    ok_rows, failures, by_id = verify_batch(
        rows, [SOURCE], "jv", "ngoko", "hash", "fake/echo"
    )
    assert failures == {} and by_id == {"s-1": SOURCE} and len(ok_rows) == 1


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


def test_join_sidecar_custom_id_column():
    joined = join_sidecar([{"sid": "s-1"}], {"s-1": SOURCE}, id_column="sid")
    assert joined[0]["answer"] == SOURCE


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
    noid = tmp_path / "noid.jsonl"
    noid.write_text('{"answer_en": "a"}\n')
    with pytest.raises(KeyError, match="id column"):
        load_input_rows(str(noid), None, "train")


def test_load_input_rows_reads_the_train_fixture():
    rows = load_input_rows("tests/fixtures/gsm8k_train_sample.jsonl", None, "train")
    assert [row["source_id"] for row in rows] == [
        "gsm8k-train-00001", "gsm8k-train-00002", "gsm8k-train-00003"
    ]
    assert all("####" in row["answer_en"] and "<<" in row["answer_en"] for row in rows)


def test_fixture_rows_verify_end_to_end(tmp_path):
    rows = load_input_rows("tests/fixtures/gsm8k_train_sample.jsonl", None, "train")
    sidecar, report = orchestrate(
        rows, "bp", echo_translate_fn(), "fake/echo", "jv", "ngoko", "hash",
        chunk_size=2, partial_path=tmp_path / "p-partial.jsonl",
    )
    assert report["failures"] == {} and report["n_ok"] == 3
    assert sorted(load_partial(tmp_path / "p-partial.jsonl")) == [
        "gsm8k-train-00001", "gsm8k-train-00002", "gsm8k-train-00003"
    ]


def test_sidecar_output_path_suffixes_capped_probes(tmp_path):
    full = sidecar_output_path(tmp_path, "gsm8k", "jv", None)
    assert full == tmp_path / "gsm8k-jv-train-solutions.jsonl"
    probe = sidecar_output_path(tmp_path, "gsm8k", "jv", 20)
    assert probe == tmp_path / "gsm8k-jv-train-solutions-rows20.jsonl"


def test_default_sidecar_repo_uses_series_template():
    assert default_sidecar_repo(
        "sanggusti/{benchmark}-{language}", "gsm8k", "jv"
    ) == "sanggusti/gsm8k-jv-solutions"


def test_push_sidecar_guards_clobber_and_pins(monkeypatch):
    calls = {}

    class FakeDataset:
        @staticmethod
        def from_list(rows):
            calls["rows"] = rows
            return FakeDataset()

        def push_to_hub(self, repo, split):
            calls["push"] = (repo, split)
            return None

    def fake_record(repo, split):
        calls["pin"] = (repo, split)
        return "deadbeef"

    monkeypatch.setitem(sys.modules, "datasets", types.SimpleNamespace(Dataset=FakeDataset))
    monkeypatch.setattr("src.utils.dataset_pins.record_live_pin", fake_record)
    with pytest.raises(ValueError, match="exists"):
        push_sidecar([{"id": "s-1"}], "repo", overwrite=False, exists_fn=lambda repo: True)
    url = push_sidecar([{"id": "s-1"}], "repo", overwrite=False, exists_fn=lambda repo: False)
    assert url == "https://huggingface.co/datasets/repo"
    assert calls["push"] == ("repo", "train")
    assert calls["pin"] == ("repo", "train")


def _fake_openai_module(monkeypatch, script):
    calls = {"n": 0}
    script = list(script)

    class FakeMessage:
        def __init__(self, content):
            self.content = content

    class FakeChoice:
        def __init__(self, content, finish_reason):
            self.message = FakeMessage(content)
            self.finish_reason = finish_reason

    class FakeCompletions:
        def create(self, **kwargs):
            calls["n"] += 1
            calls["kwargs"] = kwargs
            action = script[min(calls["n"] - 1, len(script) - 1)]
            if isinstance(action, Exception):
                raise action
            content, finish = action
            return types.SimpleNamespace(choices=[FakeChoice(content, finish)])

    class FakeClient:
        def __init__(self, **kwargs):
            calls["client"] = kwargs
            self.chat = types.SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(OpenAI=FakeClient))
    return calls


def test_openai_translate_fn_retries_transients(monkeypatch):
    calls = _fake_openai_module(monkeypatch, [
        RuntimeError("500"), ("T", "stop"),
    ])
    fn = openai_translate_fn("m", "http://e/v1", workers=1, retries=2)
    assert fn(["p"]) == ["T"]
    assert calls["n"] == 2
    assert calls["client"]["api_key"] == "EMPTY"
    assert calls["kwargs"]["temperature"] == 0.0


def test_openai_translate_fn_truncation_retries_once(monkeypatch):
    calls = _fake_openai_module(monkeypatch, [("partial", "length"), ("T", "stop")])
    fn = openai_translate_fn("m", "http://e/v1", workers=1, retries=2)
    assert fn(["p"]) == ["T"]
    assert calls["n"] == 2


def test_openai_translate_fn_persistent_truncation_raises(monkeypatch):
    calls = _fake_openai_module(monkeypatch, [("a", "length"), ("b", "length")])
    fn = openai_translate_fn("m", "http://e/v1", workers=1, retries=2)
    with pytest.raises(TruncationError, match="length"):
        fn(["p"])
    assert calls["n"] == 2
    calls = _fake_openai_module(monkeypatch, [("a", "length")])
    fn = openai_translate_fn("m", "http://e/v1", workers=1, retries=0)
    with pytest.raises(TruncationError, match="length"):
        fn(["p"])
    assert calls["n"] == 1


def test_openai_translate_fn_truncation_as_empty_yields_miss(monkeypatch):
    calls = _fake_openai_module(monkeypatch, [("a", "length"), ("b", "length")])
    fn = openai_translate_fn("m", "http://e/v1", workers=1, retries=2, truncation_as_empty=True)
    assert fn(["p"]) == [""]
    assert calls["n"] == 2
    calls = _fake_openai_module(monkeypatch, [("a", "length")])
    fn = openai_translate_fn("m", "http://e/v1", workers=1, retries=0, truncation_as_empty=True)
    assert fn(["p"]) == [""]
    assert calls["n"] == 1


def test_openai_translate_fn_truncation_as_empty_still_raises_transients(monkeypatch):
    calls = _fake_openai_module(monkeypatch, [RuntimeError("500"), RuntimeError("500"), RuntimeError("500")])
    fn = openai_translate_fn("m", "http://e/v1", workers=1, retries=2, truncation_as_empty=True)
    with pytest.raises(RuntimeError, match="500"):
        fn(["p"])
    assert calls["n"] == 3


def test_openai_translate_fn_converts_length_on_retry_exhaustion(monkeypatch):
    _fake_openai_module(monkeypatch, [RuntimeError("500"), RuntimeError("500"), ("a", "length")])
    fn = openai_translate_fn("m", "http://e/v1", workers=1, retries=2, truncation_as_empty=True)
    assert fn(["p"]) == [""]


def test_openai_translate_fn_non_length_finish_always_raises(monkeypatch):
    _fake_openai_module(monkeypatch, [("x", "content_filter")])
    fn = openai_translate_fn("m", "http://e/v1", workers=1, retries=2, truncation_as_empty=True)
    with pytest.raises(TruncationError, match="content_filter"):
        fn(["p"])


def test_openai_translate_fn_thread_pool_preserves_order(monkeypatch):
    seen = []

    class FakeMessage:
        def __init__(self, content):
            self.content = content

    class FakeChoice:
        def __init__(self, content):
            self.message = FakeMessage(content)
            self.finish_reason = "stop"

    class FakeCompletions:
        def create(self, **kwargs):
            import time as _time

            prompt = kwargs["messages"][0]["content"]
            seen.append(prompt)
            _time.sleep(0.05 * (3 - int(prompt[-1])))
            return types.SimpleNamespace(choices=[FakeChoice(f"R:{prompt}")])

    class FakeClient:
        def __init__(self, **kwargs):
            self.chat = types.SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(OpenAI=FakeClient))
    fn = openai_translate_fn("m", "http://e/v1", workers=4, retries=0)
    assert fn(["p1", "p2", "p3"]) == ["R:p1", "R:p2", "R:p3"]
    assert sorted(seen) == ["p1", "p2", "p3"]


def test_openai_translate_fn_needs_base_url_for_hub_ids():
    with pytest.raises(ValueError, match="translate_base_url"):
        openai_translate_fn("google/gemma-4-12B-it", None)
    assert callable(openai_translate_fn("google/gemma-4-12B-it", "http://endpoint:8000/v1"))


def test_resolve_translator_fake_unknown_and_openai_stamp():
    fn, version = resolve_translator(
        "fake", "m", None, 2048, 0.0, "EMPTY", 300.0, 8, 2, "L40S", 7200
    )
    assert version == "fake/echo"
    assert fn([render_solution_prompt("bp", SOURCE)]) == [SOURCE]
    with pytest.raises(ValueError, match="unknown translator"):
        resolve_translator(
            "adaption", "m", None, 2048, 0.0, "EMPTY", 300.0, 8, 2, "L40S", 7200
        )
    fn, version = resolve_translator(
        "openai_compatible", "google/gemma-4-12B-it", "http://e/v1",
        2048, 0.0, "EMPTY", 300.0, 8, 2, "L40S", 1.0,
    )
    assert version == "modal-vllm/google/gemma-4-12B-it"
    assert callable(fn)


def test_resolve_translator_threads_truncation_as_empty(monkeypatch):
    _fake_openai_module(monkeypatch, [("a", "length"), ("b", "length")])
    fn, _ = resolve_translator(
        "openai_compatible", "m", "http://e/v1",
        2048, 0.0, "EMPTY", 300.0, 1, 2, "L40S", 1.0,
        skip_budget_check=True, truncation_as_empty=True,
    )
    assert fn(["p"]) == [""]
    _fake_openai_module(monkeypatch, [("a", "length"), ("b", "length")])
    fn, _ = resolve_translator(
        "openai_compatible", "m", "http://e/v1",
        2048, 0.0, "EMPTY", 300.0, 1, 2, "L40S", 1.0,
        skip_budget_check=True,
    )
    with pytest.raises(TruncationError, match="length"):
        fn(["p"])
