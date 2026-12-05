"""No-network tests for the pro1 validation composer with fixtures."""

from pipeline.datagenerator.pro1_figures import (
    changed_literals,
    coverage_counts,
    expression_failure,
    parse_num,
    percentile,
    solved_overlap,
    word_counter,
)


def _manifest(solved, reason=None, words=None, mapping=None):
    return {
        "id": "s-1", "solved": solved, "reason": reason,
        "words": words or [], "mapping": mapping or {},
    }


def test_parse_num_tolerates_commas():
    assert parse_num("114,200") == 114200.0
    assert parse_num("42") == 42.0
    assert parse_num("n/a") is None


def test_changed_literals_counts_differences():
    assert changed_literals({"3": "7", "4": "4"}) == 1


def test_coverage_counts_and_overlap():
    manifests = {
        "en": [_manifest(True), _manifest(False, "number_words", ["three"])],
        "id": [_manifest(True), _manifest(False, "digits_not_parallel")],
    }
    counts = coverage_counts(manifests)
    assert counts["en"]["solved"] == 1 and counts["en"]["number_words"] == 1
    assert counts["id"]["digits_not_parallel"] == 1


def test_solved_overlap_needs_shared_ids():
    manifests = {
        lang: [_manifest(True) if lang == "en" else _manifest(False, "number_words")]
        for lang in ["en", "id", "jv", "su", "min", "ace", "ban", "bjn", "bug"]
    }
    overlap = solved_overlap(manifests)
    assert overlap["intersection"] == 0 and overlap["union"] == 1


def test_percentile_and_word_counter():
    assert percentile([1.0, 2.0, 3.0, 4.0], 0.5) == 2.0
    manifests = {"en": [_manifest(False, "number_words", ["two", "three"])]}
    assert word_counter(manifests) == {"two": 1, "three": 1}


def test_expression_failure_classifies_substituted_errors():
    assert expression_failure(None, {}) == "none"
    assert expression_failure("100/2", {"100": "616", "2": "0"}) == "zero_divisor"
    assert expression_failure("100/(2/3)", {"100": "616", "2": "0", "3": "5"}) == "zero_divisor"
    assert expression_failure("/5", {"5": "9"}) == "syntax"
    assert expression_failure("105(2/7)", {"105": "616", "2": "0", "7": "5"}) in ("syntax", "value")
