"""No-network tests for the ban pilot report pure cores."""

import pytest

from pipeline.evals.ban_pilot_report import (
    hf_repo_from_model,
    paired_contrast,
    parse_tier2_cell,
    summarize_cell,
)


def _samples(values, scorer="numeric_match_locale", start=0):
    return [
        {"source_id": f"id-{start + i}", "scores": {scorer: "C" if v else "I"}}
        for i, v in enumerate(values)
    ]


def test_summarize_cell_shape():
    summary = summarize_cell(_samples([1, 1, 0, 1]), "numeric_match_locale",
                             n_draws=200, seed=47)
    assert summary["n"] == 4 and summary["k"] == 3
    assert summary["accuracy"] == 0.75
    assert summary["lo95"] <= 0.75 <= summary["hi95"]
    assert summary["wilson_lo"] <= 0.75 <= summary["wilson_hi"]


def test_paired_contrast_counts_and_significance():
    left = _samples([1, 1, 1, 1, 0])
    right = _samples([0, 0, 0, 1, 1])
    contrast = paired_contrast(left, right, "numeric_match_locale",
                               n_draws=500, seed=47)
    assert contrast["n_shared"] == 5
    assert contrast["wins"] == 3 and contrast["losses"] == 1
    assert contrast["q"] == pytest.approx(0.8)
    assert contrast["estimate"] == pytest.approx(0.4)
    assert contrast["lo95"] <= 0.4 <= contrast["hi95"]
    assert 0.0 <= contrast["mcnemar_p"] <= 1.0
    assert contrast["mcnemar_chi2"] == pytest.approx((3 - 1) ** 2 / 4)


def test_paired_contrast_joins_on_shared_ids():
    left = _samples([1, 0], start=0)
    right = _samples([1, 0, 1], start=1)
    contrast = paired_contrast(left, right, "numeric_match_locale",
                               n_draws=200, seed=47)
    assert contrast["n_shared"] == 1
    assert contrast["wins"] == 0 and contrast["losses"] == 1


def test_parse_tier2_cell_reads_committed_row(tmp_path):
    report = tmp_path / "tier2.md"
    report.write_text(
        "| language | condition | replicates | n | accuracy | lo95 |\n"
        "|---|---|---|---|---|---|\n"
        "| en | native | 8 | 10552 | 0.8019 | 0.7944 |\n",
        encoding="utf-8",
    )
    row = parse_tier2_cell(report, "en", "native")
    assert row == {"accuracy": 0.8019, "n": 10552.0}
    with pytest.raises(ValueError, match="no ban/native"):
        parse_tier2_cell(report, "ban", "native")


def test_hf_repo_from_model_strips_provider():
    assert hf_repo_from_model(
        "openai-api/qwenprobe/sanggusti/dev-gsm8k-ban-rft-s01c-qwen35-2b-sft-r1"
    ) == "sanggusti/dev-gsm8k-ban-rft-s01c-qwen35-2b-sft-r1"
    assert hf_repo_from_model("openai-api/qwenprobe/Qwen/Qwen3.5-2B") == "Qwen/Qwen3.5-2B"
