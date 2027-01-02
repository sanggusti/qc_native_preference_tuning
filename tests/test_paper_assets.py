"""Paper-asset integrity: every table traces to sources, every figure exists."""

from pathlib import Path

import pytest

PAPER = Path(__file__).resolve().parents[1] / "paper"

TABLES = [
    "T1_baseline_levels.md",
    "T2_primary_family_tier0.md",
    "T3_primary_family_tier2.md",
    "T4_method_efficacy.md",
    "T5_english_cost.md",
    "T6_contamination_did.md",
    "T7_recipe_dose_response.md",
    "T8_regression_native_did.md",
    "T9_exposure_consistency.md",
    "T10_medpool_m1_gate.md",
]

TEX_TABLES = [
    "T1_baseline_levels",
    "T2_primary_family_tier0",
    "T3_primary_family_tier2",
    "T4_method_efficacy",
    "T5_english_cost",
    "T6_contamination_did",
    "T7_recipe_dose_response",
    "T8_regression_native_did",
    "T9_exposure_consistency",
    "T10_medpool_m1_gate",
]

FIGURES = [
    "F1_as_run_design",
    "F2_primary_family_tier0",
    "F3_primary_family_tier2",
    "F4_methods",
    "F5_exposure_gsm8k",
    "F6_baseline_levels",
    "F7_discordance_gsm8k",
    "F8_contamination_did",
    "F9_pro1_pipeline",
    "F10_recipe_dose_response",
    "F11_recipe_flips",
    "F12_replicate_spread",
    "F13_rft_coverage",
    "F14_tuned_levels",
    "F15_medpool_m1_gate",
]

# Internal jargon that must never leak into a paper table (glossary applied).
BANNED = ["Delta_en", "Delta_id", "english_anchor", "indonesian_anchor",
          "native_kto", "native_dpo", "dpo_discopop", "dpo_sigmoid",
          "pro1_solved", "buy-B", "s01b", "s01c"]


def test_tables_have_sources_and_reader_labels():
    for name in TABLES:
        text = (PAPER / "tables" / name).read_text()
        assert "SOURCES:" in text, name
        if "PENDING" in name:
            continue  # placeholder cites internal paths by design
        body = text.split("SOURCES:")[0]  # SOURCES paths may name internals
        for term in BANNED:
            assert term not in body, f"{name} leaks {term}"


def test_figures_exist_png_pdf_and_captions():
    captions = (PAPER / "figures" / "CAPTIONS.md").read_text()
    for stem in FIGURES:
        assert (PAPER / "figures" / f"{stem}.png").stat().st_size > 0, stem
        assert (PAPER / "figures" / f"{stem}.pdf").stat().st_size > 0, stem
        assert stem in captions, stem


def test_manifest_lists_every_artifact():
    manifest = (PAPER / "MANIFEST.md").read_text()
    for name in TABLES:
        assert name in manifest, name
    for stem in FIGURES:
        assert stem in manifest, stem


def test_latex_versions_exist_for_built_tables():
    for stem in TEX_TABLES:
        text = (PAPER / "tables" / f"{stem}.tex").read_text()
        assert "\\begin{table}" in text, stem
        assert "\\toprule" in text, stem
    assert not (PAPER / "tables" / "T8_regression_native_did_PENDING.md").exists()


SHOWCASE_CELLS = {
    "id": ["native", "english_anchor"],
    "jv": ["native", "english_anchor", "indonesian_anchor"],
    "su": ["native", "english_anchor", "indonesian_anchor"],
    "min": ["native", "english_anchor", "indonesian_anchor"],
    "bjn": ["native", "english_anchor", "indonesian_anchor"],
    "ban": ["native", "english_anchor", "indonesian_anchor"],
}


def test_showcase_figures_trace_to_local_sources():
    import json

    root = PAPER.parent
    probe = (root / "logs" / "s01b_language_medium" / "gsm8k" / "id"
             / "native" / "primary-r1" / "export.json")
    if not probe.exists():
        pytest.skip("no local eval exports (git-ignored logs/)")
    # F12: 17 family cells x 8 replicates, n=1319 each (r1-r3 ride s01b
    # twins except bjn/ban, which keep all 8 under s01c).
    n = 0
    for lang, conds in SHOWCASE_CELLS.items():
        for cond in conds:
            for rep in range(1, 9):
                series = ("s01b_language_medium"
                          if (lang not in ("bjn", "ban") and rep <= 3)
                          else "s01c_language_medium")
                path = (root / "logs" / series / "gsm8k" / lang / cond
                        / f"primary-r{rep}" / "export.json")
                assert path.exists(), path
                assert json.load(open(path))["n"] == 1319, path
                n += 1
    assert n == 136
    # F13: mined rows per language (git-ignored sampling output).
    for lang in ["en", "id", "jv", "su", "min", "bjn", "ban"]:
        for suffix in ("-train-rft.jsonl", "-train-rft-pairs.jsonl"):
            path = root / "data/rft" / f"gsm8k-{lang}{suffix}"
            assert path.stat().st_size > 0, path


def test_t8_traces_to_tuned_checks_report():
    root = PAPER.parent
    report = (root / "results/tuned_checks/tuned_checks.md").read_text()
    table = (PAPER / "tables" / "T8_regression_native_did.md").read_text()
    tex = (PAPER / "tables" / "T8_regression_native_did.tex").read_text()
    # showcase values agree across report, table and tex
    for value in ("-4.29", "235"):
        assert value in report and value in table and value in tex, value
    for verdict in ("No memorization signal", "English drops"):
        assert verdict in table and verdict in tex, verdict
    assert table.count("English drops") == 5
    assert "PENDING" not in table


def test_t10_traces_to_medpool_m1_report():
    from pipeline.evals.medpool_m1_report import BAR

    root = PAPER.parent
    report = (root / "results/medpool_m1/medpool_m1.md").read_text()
    table = (PAPER / "tables" / "T10_medpool_m1_gate.md").read_text()
    tex = (PAPER / "tables" / "T10_medpool_m1_gate.tex").read_text()
    captions = (PAPER / "figures" / "CAPTIONS.md").read_text()
    # showcase values agree across report, table and tex
    for value in ("0.584", "0.548", "0.096", "[0.522,0.643]"):
        assert value in report and value in table and value in tex, value
    assert table.count("| FAIL |") == 6
    assert "0.626" in table and BAR == 0.626
    # replicate ids stay spelled out; no placeholders left in the caption
    for text in (table, tex):
        assert " r1" not in text and " r2" not in text
    assert "F15_BASE_ACC" not in captions and "F15_BAR" not in captions
    assert "F15_medpool_m1_gate" in captions


def test_showcase_figures_trace_to_committed_sources():
    import yaml

    root = PAPER.parent
    # F13: series coverage pins feed the pin lines and caption.
    series = yaml.safe_load(open(
        root / "configs/series/s01c_language_medium.yaml"))
    assert series["sft"]["min_coverage"] == 0.35
    assert series["pref"]["min_coverage"] == 0.30
    # F14: 18 tier-2 cell rows feed the tuned levels.
    lines = (root / "results/tier2/tier2.md").read_text().splitlines()
    body = [ln for ln in lines[9:28] if ln.startswith("|")]
    assert len(body) == 19  # separator + 18 cell rows
    # F13 caption carries parsed pins and flags, no placeholders left.
    captions = (PAPER / "figures" / "CAPTIONS.md").read_text()
    assert "F13_SFT_PIN" not in captions
    assert "F13_PREF_PIN" not in captions
    assert "F13_FLAGGED" not in captions
    assert "350" in captions and "300" in captions


def test_t2_row_count_matches_source_family():
    rows = [ln for ln in (PAPER / "tables" / "T2_primary_family_tier0.md")
            .read_text().splitlines() if ln.startswith("| ")]
    assert len(rows) == 8  # header + 7 contrasts (no id pivot row)
    rows = [ln for ln in (PAPER / "tables" / "T3_primary_family_tier2.md")
            .read_text().splitlines() if ln.startswith("| ")]
    assert len(rows) == 12  # header + 11 contrasts (Holm-11)
