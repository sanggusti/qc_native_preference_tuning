"""No-network tests for derived splits and the pooled set with fixtures."""

import json
import random
import re

import pytest

from pipeline.covariates.similarity import chrf_plusplus
from pipeline.datagenerator.derive_split import (
    annotations_degenerate,
    build_nllb_row,
    build_pro1_split,
    build_rt_row,
    chain_visible_literals,
    derive_rt_nllb,
    digits_parallel,
    eval_expression,
    find_numbers,
    format_answer,
    literal_value,
    load_input_rows,
    load_jsonl,
    load_nllb_map,
    number_words,
    operator_words,
    parse_annotations,
    percent_coincidence,
    perturb_mapping,
    propagate_pro1,
    reinstantiate,
    repetition_encoding,
    repo_id,
    shift_mapping,
    substitute_numbers,
    thread_annotations,
    thread_core,
)
from pipeline.datagenerator.pool_benchmark import (
    composition_record,
    resolve_pool_languages,
    select_pooled,
)

EN_Q = "Budi has 3 apples and buys 4 more. How many in total?"
EN_A = "He starts with 3, then adds 4: <<3+4=7>>7. #### 7"
JV_Q = "Budi duwe 3 apel lan tuku 4 maneh. Piro kabehe?"
JV_A = "Dheweke duwe 3, banjur tambah 4: <<3+4=7>>7. #### 7"
CHAIN_Q = "James runs 3 sprints 3 times a week, 60 meters each. How many meters?"
CHAIN_A = "He runs <<3*3=9>>9 sprints a week, covering <<9*60=540>>540 meters. #### 540"


def _strip_numbers(text):
    return re.sub(r"\d+(?:[.,]\d+)*", "#", text)


def test_repo_id_uses_template_plus_suffix():
    assert repo_id("sanggusti/{benchmark}-{language}", "gsm8k", "jv", "-rt") == "sanggusti/gsm8k-jv-rt"
    assert repo_id("sanggusti/{benchmark}-{language}", "gsm8k", "all") == "sanggusti/gsm8k-all"


def test_build_rt_row_keeps_id_and_original_target():
    row = build_rt_row("s-1", "Budi has apples.", "7", "INSTR_EN", "q_en", "a_en")
    assert row["id"] == "s-1" and row["target"] == "7"
    assert row["language"] == "en" and row["instruction"] == "INSTR_EN"
    assert row["variant"] == "rt"


def test_build_nllb_row_keeps_id_target_and_language():
    row = build_nllb_row("s-1", "Budi duwe apel.", "7", "INSTR", "INSTR_EN", "q", "a", "jv", "ngoko")
    assert row["id"] == "s-1" and row["target"] == "7"
    assert row["language"] == "jv" and row["instruction"] == "INSTR"
    assert row["variant"] == "nllb"


def test_find_numbers_and_substitution_edges():
    assert find_numbers("Room 15, bed 1, price 2.5") == ["15", "1", "2.5"]
    assert substitute_numbers("Room 15, bed 1", {"15": "27", "1": "9"}) == "Room 27, bed 9"


def test_perturb_mapping_preserves_shape_and_seed():
    first = perturb_mapping(["3", "15", "2.5"], random.Random(47))
    assert first == perturb_mapping(["3", "15", "2.5"], random.Random(47))
    assert len(first["15"]) == 2 and first["15"][0] != "0"
    assert len(first["2.5"].split(".")[1]) == 1


def test_eval_expression_safe_grammar():
    assert eval_expression("3 + 4 * 2") == 11.0
    with pytest.raises(SyntaxError):
        eval_expression("/5")
    with pytest.raises(ZeroDivisionError):
        eval_expression("100/0")
    with pytest.raises(ValueError):
        eval_expression("__import__('os')")


def test_format_answer_and_literal_value():
    assert format_answer(7.0) == "7"
    assert format_answer(2.5) == "2.5"
    assert literal_value("1,000") == 1000.0
    assert literal_value("n/a") is None


def test_parse_annotations_in_order():
    assert parse_annotations(EN_A) == [("3+4", "7")]
    assert parse_annotations("No annotations. #### 7") == []


def test_operator_words_flags_structural_operators():
    assert operator_words("Half that much, twice as many.") == ["half", "twice"]
    assert operator_words(EN_Q) == []
    assert operator_words("The double doors open.") == ["double"]


def test_thread_annotations_reexecutes_multi_step_chain():
    expected, reason, chain = thread_annotations(CHAIN_A, {"3": "5", "60": "26"})
    assert reason == "ok" and expected == "650"
    assert [(old, new) for _, _, old, new in chain] == [(9.0, 25.0), (540.0, 650.0)]


def test_thread_annotations_rejects_unmatched_and_broken_chains():
    # Prose-derived 15 never appears as an input or prior result.
    _, reason, _ = thread_annotations(
        "She gives some away, leaving 15: <<15-5=10>>10. #### 10",
        {"20": "31", "5": "9"},
    )
    assert reason == "ambiguous"
    # Original chain does not evaluate.
    _, reason, _ = thread_annotations("Wrong: <<3+4=8>>8. #### 8", {"3": "5", "4": "6"})
    assert reason == "old_chain_broken"
    assert thread_annotations("No annotations. #### 7", {})[1] == "no_annotation"
    # Sign flip into the negative poisons count semantics.
    _, reason, _ = thread_annotations("Left: <<64-48=16>>16. #### 16", {"64": "78", "48": "427"})
    assert reason == "sign_flip"
    # Unchanged mapping and colliding target are not fresh.
    _, reason, _ = thread_annotations(EN_A, {"3": "3", "4": "4"})
    assert reason == "no_change"
    _, reason, _ = thread_annotations("Same: <<3+4=7>>7. #### 7", {"3": "4", "4": "3"})
    assert reason == "collision"


def test_thread_core_skips_validity_for_probe_mappings():
    # Same sign-flipping case threads fine on the core: probes only compare.
    expected, reason, _ = thread_core("Left: <<64-48=16>>16. #### 16", {"64": "78", "48": "427"})
    assert reason == "ok" and expected == "-349"


def test_thread_annotations_rejects_chain_target_mismatch():
    # gsm8k-test-00682 shape: unannotated algebra after the last annotation.
    _, reason, _ = thread_annotations(
        "Trim: <<140-20=120>>120. Then x+x/2=120 gives x=80. #### 80",
        {"140": "895", "20": "78"},
    )
    assert reason == "chain_target_mismatch"


def test_chain_visible_literals_freezes_unconsumed_quantities():
    # The ticket counts never enter the chain (gsm8k-test-00148 shape).
    assert chain_visible_literals(
        "Admission 12 adults, 10 children. 1 child and 1 adult ticket.",
        "Costs <<12+10=22>>22. #### 22",
    ) == ["12", "10"]


def test_percent_coincidence_needs_rate_and_hundred():
    assert percent_coincidence("Owes 100 at 8% interest.")
    assert not percent_coincidence("Owes 616 at 8% interest.")
    assert not percent_coincidence("Owes 100 with no rate.")


def test_repetition_encoding_flags_uniform_addition_chains():
    # gsm8k-test-00553 shape: 70+70 encodes times-two with 2 in the question.
    assert repetition_encoding(
        "2 cases. 70 guests, 2 bottles each.",
        "Have <<2*24=48>>48. Need <<70+70=140>>140. #### 92",
    )
    assert not repetition_encoding("5 trees. 5 birds.", "Total <<5+5=10>>10. #### 10")
    assert not repetition_encoding(EN_Q, EN_A)
    # Powers re-thread consistently and stay exempt.
    assert not repetition_encoding(
        "5 families, each calls 5.", "Rounds <<5*5=25>>25. #### 25"
    )


def test_thread_annotations_rejects_intermediate_sign_flip():
    # gsm8k-test-00448 shape: rest goes 31 to -3 mid-chain (final unaffected).
    _, reason, _ = thread_annotations(
        "Have <<48-17=31>>31. Worth <<31*25=775>>775. #### 775",
        {"48": "61", "17": "64", "25": "79"},
    )
    assert reason == "sign_flip"


def test_shift_mapping_differs_on_every_literal():
    lits = ["3", "60", "1,000", "2.5"]
    first, second = shift_mapping(lits, 1), shift_mapping(lits, 2)
    for lit in lits:
        assert len({lit, first[lit], second[lit]}) == 3


def test_annotations_degenerate_catches_input_independent_chains():
    # x/x is constant under every mapping: the occurrences are not all inputs.
    assert annotations_degenerate(
        "Half are eaten: <<2/2=1>>1. #### 1",
        [{"2": "5"}, {"2": "3"}, {"2": "4"}],
    )
    assert not annotations_degenerate(
        EN_A, [{"3": "5", "4": "6"}, {"3": "7", "4": "8"}, {"3": "9", "4": "1"}]
    )


def test_reinstantiate_recomputes_target_consistently():
    new_q, new_a, manifest = reinstantiate(EN_Q, EN_A, random.Random(47))
    assert manifest["solved"]
    a, b = int(manifest["mapping"]["3"]), int(manifest["mapping"]["4"])
    assert new_a.endswith(f"#### {a + b}")
    assert _strip_numbers(new_q) == _strip_numbers(EN_Q)
    assert _strip_numbers(new_a) == _strip_numbers(EN_A.replace("#### 7", f"#### {a + b}"))


def test_reinstantiate_falls_back_unperturbed_when_unsolvable():
    new_q, new_a, manifest = reinstantiate("How are you?", "Fine. #### 1", random.Random(47))
    assert (new_q, new_a) == ("How are you?", "Fine. #### 1")
    assert manifest["solved"] is False


def test_propagate_pro1_applies_same_mapping_across_languages():
    rows = {"en": {"question": EN_Q, "answer": EN_A}, "jv": {"question": JV_Q, "answer": JV_A}}
    out, manifest = propagate_pro1(rows, seed=47)
    assert manifest["solved"]
    assert out["en"][0]["answer"].split("####")[1].strip() == out["jv"][0]["answer"].split("####")[1].strip()
    assert _strip_numbers(out["jv"][0]["question"]) == _strip_numbers(JV_Q)
    for literal, new in manifest["mapping"].items():
        assert literal not in out["en"][0]["question"] or literal == new


def test_load_jsonl_round_trip(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text(json.dumps({"a": 1}) + "\n", encoding="utf-8")
    assert load_jsonl(path) == [{"a": 1}]


def test_select_pooled_exact_total_and_rotation():
    pool = {lang: [{"id": f"{lang}-{i}"} for i in range(10)] for lang in ("id", "jv", "su")}
    selected, composition = select_pooled(pool, 10, seed=47)
    assert len(selected) == 10
    assert composition == {"id": 4, "jv": 3, "su": 3}
    assert all("pool_language" in row for row in selected)
    again, _ = select_pooled(pool, 10, seed=47)
    assert [r["id"] for r in selected] == [r["id"] for r in again]


def test_select_pooled_raises_on_short_language():
    pool = {"id": [{"id": "x"}], "jv": [{"id": f"j-{i}"} for i in range(10)]}
    with pytest.raises(ValueError, match="needs"):
        select_pooled(pool, 10, seed=47)


def test_composition_record():
    record = composition_record({"id": 4, "jv": 3}, seed=47)
    assert record == {"seed": 47, "total": 7, "per_language": {"id": 4, "jv": 3}, "excluded": []}
    record = composition_record({"id": 4, "jv": 3}, seed=47, excluded=["bug", "bjn"])
    assert record["excluded"] == ["bjn", "bug"]


def test_resolve_pool_languages_excludes_provisional():
    admitted, excluded = resolve_pool_languages(
        ["en", "id", "jv", "bjn", "bug"], ["bjn", "bug"]
    )
    assert admitted == ["en", "id", "jv"]
    assert excluded == ["bjn", "bug"]
    admitted, excluded = resolve_pool_languages(["en", "id"], None)
    assert (admitted, excluded) == (["en", "id"], [])
    admitted, _ = resolve_pool_languages(["en", "all"], [])
    assert admitted == ["en"]


def test_resolve_pool_languages_rejects_unknown_and_empty():
    with pytest.raises(ValueError, match="non-series"):
        resolve_pool_languages(["en", "id"], ["xx"])
    with pytest.raises(ValueError, match="no language"):
        resolve_pool_languages(["bug"], ["bug"])


def test_select_pooled_over_admitted_languages_only():
    pool = {lang: [{"id": f"{lang}-{i}"} for i in range(10)] for lang in ("id", "jv", "bug")}
    admitted, excluded = resolve_pool_languages(sorted(pool), ["bug"])
    selected, composition = select_pooled({lang: pool[lang] for lang in admitted}, 10, seed=47)
    assert composition == {"id": 5, "jv": 5}
    assert {row["pool_language"] for row in selected} == {"id", "jv"}
    assert composition_record(composition, seed=47, excluded=excluded)["excluded"] == ["bug"]


def test_load_nllb_map(tmp_path):
    path = tmp_path / "nllb.jsonl"
    path.write_text(
        '{"source_id": "a", "translated_text": "A!"}\n'
        '{"source_id": "b", "translated_text": "B!"}\n',
        encoding="utf-8",
    )
    assert load_nllb_map(path) == {"a": "A!", "b": "B!"}


def test_load_input_rows_needs_exactly_one_source():
    with pytest.raises(ValueError, match="exactly one"):
        load_input_rows(None, None, "test")
    with pytest.raises(ValueError, match="exactly one"):
        load_input_rows("a.jsonl", "user/repo", "test")


def test_derive_rt_nllb_joins_and_rejects_gaps():
    rows = [{
        "id": "s-1", "target": "7", "question": JV_Q,
        "instruction": "I", "instruction_en": "IEN",
        "question_en": EN_Q, "answer_en": EN_A,
    }]
    rt = derive_rt_nllb(rows, {"s-1": "BACK"}, "rt", "jv", "ngoko")
    assert rt[0]["question"] == "BACK" and rt[0]["language"] == "en"
    assert rt[0]["rt_chrf"] == round(chrf_plusplus("BACK", EN_Q), 1)
    nllb = derive_rt_nllb(rows, {"s-1": "JV2"}, "nllb", "jv", "ngoko")
    assert nllb[0]["question"] == "JV2" and nllb[0]["language"] == "jv"
    with pytest.raises(ValueError, match="no NLLB output"):
        derive_rt_nllb(rows, {}, "rt", "jv", "ngoko")


def test_build_pro1_split_substitutes_and_recomputes():
    en = [{
        "id": "s-1", "question": EN_Q, "question_en": EN_Q, "answer_en": EN_A,
    }]
    lang = [{"id": "s-1", "question": JV_Q, "target": "7"}]
    rows, manifest = build_pro1_split(en, lang, seed=47)
    assert rows[0]["variant"] == "pro1"
    assert manifest["s-1"]["solved"] is True
    assert rows[0]["target"] == manifest["s-1"]["expected"]
    assert rows[0]["question"] != JV_Q  # same mapping applied to the translation


def test_build_pro1_split_keeps_unsolved_items():
    en = [{"id": "s-1", "question_en": "no numbers here", "answer_en": "no solution"}]
    lang = [{"id": "s-1", "question": "ora ana angka", "target": "7"}]
    rows, manifest = build_pro1_split(en, lang, seed=47)
    assert manifest["s-1"]["solved"] is False
    assert rows[0]["question"] == "ora ana angka" and rows[0]["target"] == "7"


def test_build_pro1_split_requires_shared_ids():
    en = [{"id": "s-1", "question": EN_Q, "answer_en": EN_A}]
    with pytest.raises(ValueError, match="lacks id"):
        build_pro1_split(en, [], seed=47)


def test_number_words_flags_cardinals_not_ordinals_or_operators():
    assert number_words("She eats three eggs and a dozen more.") == ["three", "dozen"]
    assert number_words("Twenty-three birds.") == ["twenty", "three"]
    assert number_words("The first month and twice as many.") == []
    assert number_words(EN_Q) == []


def test_digits_parallel_compares_multisets():
    assert digits_parallel(EN_Q, JV_Q)
    assert not digits_parallel(EN_Q, "Budi duwe 3 apel lan tuku 4 lan 4 maneh.")
    assert not digits_parallel("Costs 0.5 dollars", "Regane 0,5 dolar")


def test_build_pro1_split_skips_number_word_items():
    en_q = "Janet's ducks lay 16 eggs. She eats three every morning."
    en_a = "She sells 16 - 3 = <<16-3=13>>13. #### 13"
    en = [{"id": "s-1", "question": en_q, "question_en": en_q, "answer_en": en_a}]
    lang = [{"id": "s-1", "question": "Bebek 16 endhog.", "question_en": en_q,
             "answer_en": en_a, "target": "13"}]
    rows, manifest = build_pro1_split(en, lang, seed=47)
    assert manifest["s-1"]["solved"] is False
    assert manifest["s-1"]["reason"] == "number_words"
    assert rows[0]["question"] == "Bebek 16 endhog."  # untouched passthrough
    assert rows[0]["target"] == "13" and rows[0]["pro1_solved"] is False


def test_build_pro1_split_skips_nonparallel_translations():
    en = [{"id": "s-1", "question": EN_Q, "question_en": EN_Q, "answer_en": EN_A}]
    lang = [{"id": "s-1", "question": "Budi duwe telu apel lan tuku 4 maneh.",
             "target": "7"}]
    rows, manifest = build_pro1_split(en, lang, seed=47)
    assert manifest["s-1"]["solved"] is False
    assert manifest["s-1"]["reason"] == "digits_not_parallel"
    assert rows[0]["question"].startswith("Budi duwe telu")


def test_build_pro1_split_labels_threading_reason():
    en = [{"id": "s-1", "question_en": "no numbers here", "answer_en": "no solution"}]
    lang = [{"id": "s-1", "question": "ora ana angka", "target": "7"}]
    _, manifest = build_pro1_split(en, lang, seed=47)
    assert manifest["s-1"]["reason"] == "no_annotation"


def test_build_pro1_split_skips_operator_word_items():
    en_q = "Ann has 2 apples. She eats half of them."
    en_a = "She eats <<2/2=1>>1. #### 1"
    en = [{"id": "s-1", "question": en_q, "question_en": en_q, "answer_en": en_a}]
    lang = [{"id": "s-1", "question": "Ann duwe 2 apel.", "target": "1"}]
    rows, manifest = build_pro1_split(en, lang, seed=47)
    assert manifest["s-1"]["solved"] is False
    assert manifest["s-1"]["reason"] == "operator_words"
    assert rows[0]["question"] == "Ann duwe 2 apel."


def test_build_pro1_split_skips_percent_coincidence():
    en_q = "Ann owes 100 dollars at 8% interest."
    en_a = "Interest: <<100*8/100=8>>8. #### 8"
    en = [{"id": "s-1", "question": en_q, "question_en": en_q, "answer_en": en_a}]
    lang = [{"id": "s-1", "question": "Ann utang 100 dolar.", "target": "8"}]
    _, manifest = build_pro1_split(en, lang, seed=47)
    assert manifest["s-1"]["reason"] == "percent_coincidence"


def test_build_pro1_split_freezes_chain_invisible_counts():
    # gsm8k-test-00148 shape: the chain prices one ticket, so the counts stay.
    en_q = "Admission 12 adults, 10 children. 1 child and 1 adult ticket."
    en_a = "Costs <<12+10=22>>22. #### 22"
    en = [{"id": "s-1", "question": en_q, "question_en": en_q, "answer_en": en_a}]
    lang = [{"id": "s-1", "question": en_q, "target": "22"}]
    rows, manifest = build_pro1_split(en, lang, seed=47)
    assert manifest["s-1"]["solved"] is True
    assert "1 child and 1 adult" in rows[0]["question"]
    assert rows[0]["target"] == manifest["s-1"]["expected"]
