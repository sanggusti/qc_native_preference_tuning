"""No-network tests for the tier-1 report driver (synthetic mini-matrix)."""

import json
from pathlib import Path

import pytest
from omegaconf import OmegaConf

import pipeline.evals.tier1_report as tier1_report
import pipeline.evals.tier_report as tier0_report
from pipeline.evals.tier1_report import (
    bh_adjusted_per_language,
    cleared_languages,
    derive_contrast_role,
    derive_methods,
    e7_inputs,
    fmt_p,
    load_regression_runs,
    main,
    method_contrasts,
    method_languages,
    ordered_runs,
    regression_contrasts,
    require_tier1_coverage,
)
from src.analysis import inference as inf


def _samples(values, start=0):
    return [
        {"source_id": f"s{i}", "scores": {"match": v},
         "completion_words": 10, "cap_hit_approx": False}
        for i, v in enumerate(values, start)
    ]


def test_cleared_languages_defaults_to_tier1():
    series = {
        "analysis": {"floor_cleared": ["en", "id", "bjn"]},
        "tiers": {"languages": {"bjn": 2}},
    }
    assert cleared_languages(series) == ["en", "id"]
    assert cleared_languages(series, 2) == ["en", "id", "bjn"]


def _cells():
    cells = {}
    spec = {
        ("min", "native_kto"): [0.35, 0.36],
        ("min", "native"): [0.30, 0.31],
        ("en", "native_kto"): [0.80, 0.81],
        ("en", "native"): [0.79, 0.80],
    }
    for (lang, cond), accs in spec.items():
        for rep, acc in enumerate(accs, 1):
            n1 = int(acc * 200)
            cells[("gsm8k", lang, cond, rep, None)] = _samples(
                [1.0] * n1 + [0.0] * (200 - n1))
    return cells


def _methods():
    return {"kto": {"native": "native_kto", "regression": "regression_kto"}}


def test_method_languages_scope_per_tier():
    series = {
        "analysis": {"floor_cleared": ["en", "id", "ban", "bjn"]},
        "tiers": {"languages": {"ban": 2, "bjn": 2}},
    }
    assert method_languages(series, 1, set()) == ["en", "id"]
    assert method_languages(series, 1, {"en"}) == ["id"]
    assert method_languages(series, 2, {"ban"}) == ["bjn"]
    assert method_languages(series, 2, set()) == ["ban", "bjn"]


def test_derive_methods_pairs_native_with_regression():
    series = {
        "conditions": {
            "native": {"tier": 0}, "native_contrast": {"tier": 1},
            "native_pro1": {"eval_variant": "pro1", "tier": 0},
            "native_kto": {"tier": 1}, "regression_kto": {"tier": 1},
            "native_dpo_sigmoid": {"tier": 1},
        },
    }
    assert derive_methods(series) == {
        "kto": {"native": "native_kto", "regression": "regression_kto"},
        "dpo_sigmoid": {"native": "native_dpo_sigmoid", "regression": ""},
    }


def test_derive_contrast_role_needs_exactly_one_other_base():
    assert derive_contrast_role(
        {"base_models": {"primary": "a", "contrast": "b"}}, "primary") == "contrast"
    with pytest.raises(ValueError, match="exactly one contrast base"):
        derive_contrast_role({"base_models": {"primary": "a"}}, "primary")


def test_load_regression_runs_rejects_multi_eval_languages(tmp_path, monkeypatch):
    def _cell(eval_lang):
        return {
            "tier": 1, "benchmark": "gsm8k", "base_role": "primary",
            "eval_language": eval_lang, "condition": "regression_kto",
            "replicate": 1, "eval_variant": None, "train_language": "min",
        }

    monkeypatch.setattr(tier1_report, "load_series", lambda name: {"series": name})
    monkeypatch.setattr(
        tier1_report, "expand_matrix",
        lambda series: [_cell("en"), _cell("id")])
    with pytest.raises(ValueError, match="spans eval languages"):
        load_regression_runs(
            str(tmp_path), "s01c", 1, "gsm8k", "primary", "regression_kto")


def test_load_regression_runs_separates_trains(tmp_path, monkeypatch):
    for train in ("id", "min"):
        for rep in (1, 2):
            path = (
                tmp_path / "s01c" / "gsm8k" / "en" / f"regression_kto-{train}"
                / f"primary-r{rep}" / "export.json"
            )
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"samples": _samples([1.0, 0.0])}))

    def _cell(train, rep):
        return {
            "tier": 1, "benchmark": "gsm8k", "base_role": "primary",
            "eval_language": "en", "condition": "regression_kto",
            "replicate": rep, "eval_variant": None, "train_language": train,
        }

    monkeypatch.setattr(tier1_report, "load_series", lambda name: {"series": name})
    monkeypatch.setattr(
        tier1_report, "expand_matrix",
        lambda series: [_cell(t, r) for t in ("id", "min") for r in (1, 2)])
    runs, missing = load_regression_runs(
        str(tmp_path), "s01c", 1, "gsm8k", "primary", "regression_kto")
    assert not missing
    assert sorted(runs) == [
        ("id", 1), ("id", 2), ("min", 1), ("min", 2)]
    assert ordered_runs(runs, "min") == [[1.0, 0.0], [1.0, 0.0]]


def test_require_tier1_coverage_names_gaps(monkeypatch):
    methods = _methods()
    cells = _cells()
    reg_runs = {"regression_kto": {
        (lang, rep): [] for lang in ("en", "min") for rep in (1, 2)}}
    monkeypatch.setattr(tier1_report, "expand_matrix", lambda series: [])
    require_tier1_coverage(
        cells, {}, {}, reg_runs, methods, ["en", "min"], [], [1, 2],
        "gsm8k", {})
    del cells[("gsm8k", "min", "native_kto", 2, None)]
    with pytest.raises(ValueError, match="min/native_kto"):
        require_tier1_coverage(
            cells, {}, {}, reg_runs, methods, ["en", "min"], [],
            [1, 2], "gsm8k", {})
    cells[("gsm8k", "min", "native_kto", 2, None)] = _samples([1.0])
    del reg_runs["regression_kto"][("min", 1)]
    with pytest.raises(ValueError, match="min/regression_kto"):
        require_tier1_coverage(
            cells, {}, {}, reg_runs, methods, ["en", "min"], [],
            [1, 2], "gsm8k", {})


def test_require_tier1_coverage_tier2_skips_contrast(monkeypatch):
    methods = _methods()
    cells = {
        ("gsm8k", "bjn", "native_kto", rep, None): _samples([1.0])
        for rep in (1, 2)
    }
    ref = {
        ("gsm8k", "bjn", "native", rep, None): _samples([1.0])
        for rep in (1, 2)
    }
    ref[("gsm8k", "bjn", "base", 0, None)] = _samples([1.0])
    reg_runs = {"regression_kto": {("bjn", 1): [], ("bjn", 2): []}}
    monkeypatch.setattr(tier1_report, "expand_matrix", lambda series: [])
    require_tier1_coverage(
        cells, {}, ref, reg_runs, methods, ["bjn"], [], [1, 2],
        "gsm8k", {}, tier=2)
    del ref[("gsm8k", "bjn", "native", 2, None)]
    with pytest.raises(ValueError, match="bjn/native"):
        require_tier1_coverage(
            cells, {}, ref, reg_runs, methods, ["bjn"], [], [1, 2],
            "gsm8k", {}, tier=2)


def test_require_tier1_coverage_checks_anchor_contrast(monkeypatch):
    anchor = [
        {"tier": 1, "benchmark": "gsm8k", "condition": "english_anchor_contrast",
         "eval_language": "id", "replicate": rep}
        for rep in (1, 2)
    ]
    monkeypatch.setattr(tier1_report, "expand_matrix", lambda series: anchor)
    cells = {("gsm8k", "id", "english_anchor_contrast", 1, None): _samples([1.0])}
    with pytest.raises(ValueError, match="id/english_anchor_contrast"):
        require_tier1_coverage(
            {}, cells, {}, {}, {}, [], [], [1, 2], "gsm8k", {})


def test_method_contrasts_kto_minus_sft():
    contrasts = method_contrasts(
        _cells(), _cells(), "gsm8k", _methods(), ["min"], 200, 47)
    assert len(contrasts) == 1
    assert contrasts[0]["label"] == "kto-sft(min)"
    assert contrasts[0]["estimate"] == pytest.approx(5.0)
    assert contrasts[0]["family"] == "exploratory (BH)"


def test_method_contrasts_seed_order_proof():
    """Permuting method_langs keeps each label's bootstrap draws identical."""
    first = method_contrasts(_cells(), _cells(), "gsm8k", _methods(), ["min", "en"], 200, 47)
    second = method_contrasts(_cells(), _cells(), "gsm8k", _methods(), ["en", "min"], 200, 47)
    by_label = {c["label"]: c for c in second}
    assert [c["label"] for c in first] == ["kto-sft(min)", "kto-sft(en)"]
    for contrast in first:
        twin = by_label[contrast["label"]]
        assert (contrast["lo95"], contrast["hi95"], contrast["p"]) == (
            twin["lo95"], twin["hi95"], twin["p"])


def test_regression_contrasts_cost_vs_base():
    reg = {("min", 1): [0.0] * 140 + [1.0] * 60,
           ("min", 2): [0.0] * 138 + [1.0] * 62}
    base_en = [0.0] * 120 + [1.0] * 80
    contrasts = regression_contrasts(
        {"regression_kto": reg}, base_en, "en", _methods(), ["min"], 200, 47)
    assert len(contrasts) == 1
    assert contrasts[0]["estimate"] == pytest.approx(-9.5)
    assert contrasts[0]["kind"] == "english-cost"
    assert contrasts[0]["label"] == "en-cost:kto(min)"


def test_fmt_p_floors_tiny_values():
    assert fmt_p(0.0) == "<0.0001"
    assert fmt_p(0.00009) == "<0.0001"
    assert fmt_p(0.0435) == "0.0435"


def test_e7_inputs_builds_gaps_and_signs():
    ref = {}
    contrast = {}
    for lang, acc, cacc in (("en", 0.80, 0.81), ("id", 0.70, 0.62), ("min", 0.30, 0.28)):
        for rep in (1, 2):
            n1, n2 = int(acc * 200), int(cacc * 200)
            ref[("gsm8k", lang, "native", rep, None)] = _samples(
                [1.0] * n1 + [0.0] * (200 - n1))
            contrast[("gsm8k", lang, "native_contrast", rep, None)] = _samples(
                [1.0] * n2 + [0.0] * (200 - n2))
        ref[("gsm8k", lang, "base", 0, None)] = _samples([1.0] * 100)
        contrast[("gsm8k", lang, "base_contrast", 0, None)] = _samples([1.0] * 100)
    gaps, signs = e7_inputs(
        ref, contrast, "gsm8k", ["en", "id", "min"],
        {"id": 0.30, "min": 0.15}, 200, 47)
    assert [gap["label"] for gap in gaps] == ["en-id", "en-min", "id-min"]
    assert set(signs) == {"en-id", "en-min", "id-min"}
    assert all(gap["above_floor_both"] for gap in gaps)
    assert gaps[0]["estimate"] == pytest.approx(0.10)


def test_main_rejects_bad_tier():
    with pytest.raises(ValueError, match="takes 1 or 2"):
        main(["--tier", "3"])


def test_main_rejects_unknown_methods_and_trains():
    with pytest.raises(ValueError, match="not in the series design"):
        main(["--series", "s01c_language_medium", "--methods", "nope"])
    with pytest.raises(ValueError, match="not cleared languages"):
        main(["--series", "s01c_language_medium", "--parked-trains", "xx"])


def test_main_twin_report_end_to_end(tmp_path, monkeypatch):
    from pipeline.evals.run_cells import cell_log_dir
    from pipeline.evals.tier_report import resolve_log_series

    series = OmegaConf.create({
        "series": "mini", "replicates": [1, 2],
        "base_models": {"primary": "a", "contrast": "b"},
        "analysis": {"floor_cleared": ["en", "min"], "floor": {}},
        "generation": {"temperature": 0.0},
        "sft": {
            "hyperparams": {}, "solutions": True,
            "solutions_suffix": "-rft", "min_coverage": 0.3,
            "seeds": [11, 22],
        },
        "conditions": {
            "native": {"tier": 0}, "base": {"tier": 0},
            "english_anchor": {"train": "en"},
            "sft_check": {"eval_languages": ["en"]},
            "native_contrast": {"tier": 1}, "base_contrast": {"tier": 1},
            "native_kto": {"tier": 1}, "regression_kto": {"tier": 1},
            "english_anchor_kto": {"tier": 1},
        },
    })

    def _cell(tier, base, lang, cond, rep, train=None, eval_lang=None):
        return {
            "tier": tier, "benchmark": "gsm8k", "base_role": base,
            "eval_language": eval_lang or lang, "condition": cond,
            "replicate": rep, "eval_variant": None, "train_language": train,
        }

    matrix = [
        _cell(1, "primary", "en", "native_kto", r) for r in (1, 2)
    ] + [
        _cell(1, "primary", "min", "native_kto", r) for r in (1, 2)
    ] + [
        _cell(1, "primary", "min", "regression_kto", r,
              train="min", eval_lang="en") for r in (1, 2)
    ] + [
        _cell(1, "primary", "en", "regression_kto", r,
              train="en", eval_lang="en") for r in (1, 2)
    ] + [
        _cell(1, "contrast", lang, cond, rep)
        for lang in ("en", "min") for cond, rep in
        [("native_contrast", 1), ("native_contrast", 2)]
    ] + [
        _cell(1, "contrast", lang, "base_contrast", 0) for lang in ("en", "min")
    ] + [
        _cell(0, "primary", lang, cond, rep)
        for lang in ("en", "min") for cond, rep in
        [("native", 1), ("native", 2)]
    ] + [
        _cell(0, "primary", lang, "base", 0) for lang in ("en", "min")
    ]
    for cell in matrix:
        tree = (
            resolve_log_series("mini", "twins", [0, 1, 2], cell["replicate"])
            if cell["tier"] == 0 else "mini")
        export = Path(cell_log_dir(str(tmp_path), tree, cell)) / "export.json"
        export.parent.mkdir(parents=True, exist_ok=True)
        acc = 0.6 if cell["eval_language"] == "en" else 0.4
        n1 = int(acc * 60)
        export.write_text(json.dumps({"samples": _samples(
            [1.0] * n1 + [0.0] * (60 - n1))}))

    monkeypatch.setattr(tier1_report, "load_series", lambda name: series)
    monkeypatch.setattr(tier1_report, "expand_matrix", lambda series: matrix)
    monkeypatch.setattr(tier0_report, "load_series", lambda name: series)
    monkeypatch.setattr(tier0_report, "expand_matrix", lambda series: matrix)
    common = ["--log-root", str(tmp_path), "--series", "mini",
              "--methods", "kto",
              "--twin-series", "twins", "--twin-replicates", "0,1,2",
              "--draws", "200", "--seed", "47"]
    out = tmp_path / "report"
    result = main(common + ["--output-dir", str(out)])
    assert len(result["contrasts"]) == 4  # 2 method + 2 regression
    assert all("p_bh" in row and "p_raw" in row for row in result["contrasts"])
    assert result["verdict"]["verdict"] == "not testable at this precision"
    page = (out / "tier1.md").read_text()
    assert "E7 verdict" in page
    assert "p_raw" in page
    assert "unpurchased method arms" in page
    provenance = json.loads((out / "provenance.json").read_text())
    assert provenance["params"]["methods"] == ["kto"]
    assert provenance["params"]["twin_replicates"] == [0, 1, 2]
    assert len(provenance["logs"]) == len(matrix)
    assert any("/twins/" in entry["path"] for entry in provenance["logs"])
    out_parked = tmp_path / "parked"
    parked = main(common + ["--parked-trains", "en",
                            "--output-dir", str(out_parked)])
    assert [row["label"] for row in parked["contrasts"]] == [
        "kto-sft(min)", "en-cost:kto(min)"]


def test_main_tier2_methods_end_to_end(tmp_path, monkeypatch):
    from pipeline.evals.run_cells import cell_log_dir

    series = OmegaConf.create({
        "series": "mini", "replicates": [1, 2],
        "base_models": {"primary": "a", "contrast": "b"},
        "analysis": {"floor_cleared": ["en", "ban", "bjn"], "floor": {}},
        "tiers": {"languages": {"ban": 2, "bjn": 2}},
        "generation": {"temperature": 0.0},
        "sft": {
            "hyperparams": {}, "solutions": True,
            "solutions_suffix": "-rft", "min_coverage": 0.3,
            "seeds": [11, 22],
        },
        "conditions": {
            "native": {"tier": 0}, "base": {"tier": 0},
            "english_anchor": {"train": "en"},
            "native_kto": {"tier": 1}, "regression_kto": {"tier": 1},
            "native_dpo_sigmoid": {"tier": 1},
            "regression_dpo_sigmoid": {"tier": 1},
        },
    })

    def _cell(tier, lang, cond, rep, train=None, eval_lang=None):
        return {
            "tier": tier, "benchmark": "gsm8k", "base_role": "primary",
            "eval_language": eval_lang or lang, "condition": cond,
            "replicate": rep, "eval_variant": None, "train_language": train,
        }

    matrix = (
        [_cell(2, "bjn", "native_kto", r, train="bjn") for r in (1, 2)]
        + [_cell(2, "bjn", "native_dpo_sigmoid", r, train="bjn")
           for r in (1, 2)]
        + [_cell(2, "en", "regression_kto", r, train="bjn", eval_lang="en")
           for r in (1, 2)]
        + [_cell(2, "en", "regression_dpo_sigmoid", r, train="bjn",
                 eval_lang="en") for r in (1, 2)]
        + [_cell(2, "bjn", "native", r, train="bjn") for r in (1, 2)]
        + [_cell(2, "bjn", "base", 0)]
        + [_cell(0, "en", "base", 0)]
    )
    for cell in matrix:
        tree = "twins" if cell["tier"] == 0 else "mini"
        export = Path(cell_log_dir(str(tmp_path), tree, cell)) / "export.json"
        export.parent.mkdir(parents=True, exist_ok=True)
        acc = 0.8 if cell["eval_language"] == "en" else 0.5
        n1 = int(acc * 60)
        export.write_text(json.dumps({"samples": _samples(
            [1.0] * n1 + [0.0] * (60 - n1))}))

    monkeypatch.setattr(tier1_report, "load_series", lambda name: series)
    monkeypatch.setattr(tier1_report, "expand_matrix", lambda series: matrix)
    monkeypatch.setattr(tier0_report, "load_series", lambda name: series)
    monkeypatch.setattr(tier0_report, "expand_matrix", lambda series: matrix)
    out = tmp_path / "tier2_methods"
    result = main(["--log-root", str(tmp_path), "--series", "mini",
                   "--tier", "2", "--methods", "kto,dpo_sigmoid",
                   "--parked-trains", "ban",
                   "--twin-series", "twins", "--twin-replicates", "0",
                   "--output-dir", str(out),
                   "--draws", "200", "--seed", "47"])
    assert [row["label"] for row in result["contrasts"]] == [
        "kto-sft(bjn)", "dpo_sigmoid-sft(bjn)",
        "en-cost:kto(bjn)", "en-cost:dpo_sigmoid(bjn)"]
    assert result["verdict"] is None
    assert result["gaps"] == []
    page = (out / "tier2_methods.md").read_text()
    assert "separate from the tier-1 BH families" in page
    assert "E7 verdict" not in page
    assert "## Contrast block" not in page
    assert (out / "contrasts.png").exists()
    provenance = json.loads((out / "provenance.json").read_text())
    assert provenance["params"]["tier"] == 2
    assert provenance["params"]["parked_trains"] == ["ban"]
    assert provenance["params"]["methods"] == ["dpo_sigmoid", "kto"]
    assert any("/twins/" in entry["path"] for entry in provenance["logs"])


def test_bh_adjusted_per_language_keeps_families_separate():
    rows = [
        {"language": "bjn", "p": 0.01},
        {"language": "ban", "p": 0.01},
        {"language": "bjn", "p": 0.04},
        {"language": "ban", "p": 0.50},
    ]
    got = bh_adjusted_per_language(rows, ["bjn", "ban"])
    assert got[0:4:2] == inf.bh_adjusted([0.01, 0.04])
    assert got[1:4:2] == inf.bh_adjusted([0.01, 0.50])
    pooled = inf.bh_adjusted([0.01, 0.01, 0.04, 0.50])
    assert got != pooled


def test_bh_adjusted_per_language_rejects_uncovered_rows():
    rows = [{"language": "bjn", "p": 0.01, "label": "kto-sft(bjn)"}]
    with pytest.raises(AssertionError, match="ace-cost"):
        bh_adjusted_per_language(
            rows + [{"language": "ace", "p": 0.02, "label": "ace-cost"}],
            ["bjn"],
        )
