"""No-network tests for the tier-0/tier-2 report driver (synthetic mini-matrix)."""

import json
from pathlib import Path

import pytest

import pipeline.evals.tier_report as tier_report
from pipeline.evals.tier_report import (
    cell_runs,
    check_twin_design,
    contrast_discordance,
    family_languages,
    load_tier_exports,
    main,
    merge_tier_cells,
    pooled_accuracy,
    primary_contrasts,
    replicate_panel,
    require_family_coverage,
    resolve_log_series,
)
from src.analysis.equivalence import summarize_primary_family


def _samples(values, start=0):
    return [
        {"source_id": f"s{i}", "scores": {"match": v},
         "completion_words": 10, "cap_hit_approx": False}
        for i, v in enumerate(values, start)
    ]


def _cells():
    cells = {}
    spec = {
        ("en", "native"): [0.8, 0.81, 0.79],
        ("id", "native"): [0.7, 0.71, 0.69],
        ("id", "english_anchor"): [0.6, 0.61, 0.59],
        ("jv", "native"): [0.3, 0.31, 0.29],
        ("jv", "english_anchor"): [0.2, 0.21, 0.19],
        ("jv", "indonesian_anchor"): [0.25, 0.26, 0.24],
    }
    for (lang, cond), accs in spec.items():
        for rep, acc in enumerate(accs, 1):
            n1 = int(acc * 200)
            cells[("gsm8k", lang, cond, rep, None)] = _samples(
                [1.0] * n1 + [0.0] * (200 - n1))
    return cells


def _series():
    return {
        "analysis": {"floor_cleared": ["en", "id", "jv"]},
        "conditions": {
            "english_anchor": {"train": "en"},
            "indonesian_anchor": {
                "train": "id", "exclude_eval_languages": ["en", "id"]},
        },
        "replicates": [1, 2, 3],
    }


def test_cell_runs_orders_replicates():
    runs, scorer = cell_runs(_cells(), "gsm8k", "id", "native")
    assert scorer == "match"
    assert [sum(run) for run in runs] == [140.0, 142.0, 138.0]
    assert pooled_accuracy(runs) == pytest.approx(0.7)


def test_family_languages_derive_from_series():
    delta_en, delta_id = family_languages(_series())
    assert delta_en == ["id", "jv"]
    assert delta_id == ["jv"]


def test_merge_tier_cells_excludes_overlap():
    key = ("gsm8k", "en", "regression", 1, None)
    lower = {key: [{"scores": {"match": 1.0}}]}
    merged, dupes = merge_tier_cells(lower, dict(lower))
    assert merged == {}
    assert dupes == [key]
    upper = {("gsm8k", "bjn", "native", 1, None): []}
    merged, dupes = merge_tier_cells(lower, upper)
    assert merged == {**lower, **upper}
    assert dupes == []


def _tier2_series():
    return {
        "series": "mini",
        "replicates": [1],
        "conditions": {
            "english_anchor": {"train": "en"},
            "indonesian_anchor": {
                "train": "id", "eval": {"tiers": [0, 2]},
                "exclude_eval_languages": ["en", "id"],
            },
        },
        "tiers": {"languages": {"bjn": 2}},
        "analysis": {"floor_cleared": ["en", "id", "bjn"]},
        "pool_exclude": ["bjn"],
    }


def _tier2_matrix():
    cells = []
    for replicate in (1, 2):
        for lang, tier in (("en", 0), ("id", 0), ("bjn", 2)):
            for condition in ("native", "english_anchor"):
                cells.append({
                    "tier": tier, "benchmark": "gsm8k", "base_role": "primary",
                    "eval_language": lang, "condition": condition,
                    "replicate": replicate, "eval_variant": None,
                })
        for lang, tier in (("id", 0), ("bjn", 2)):
            cells.append({
                "tier": tier, "benchmark": "gsm8k", "base_role": "primary",
                "eval_language": lang, "condition": "indonesian_anchor",
                "replicate": replicate, "eval_variant": None,
            })
    return cells


def _write_tier2_exports(root, series_name, matrix):
    from pipeline.evals.run_cells import cell_log_dir

    for cell in matrix:
        path = Path(cell_log_dir(str(root), series_name, cell)) / "export.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"samples": _samples([1.0, 0.0, 1.0])}))


def _run_tier2_main(tmp_path, monkeypatch, argv, skip_langs=()):
    series = _tier2_series()
    matrix = _tier2_matrix()
    out = tmp_path / "out"
    monkeypatch.setattr(tier_report, "load_series", lambda name: series)
    monkeypatch.setattr(tier_report, "expand_matrix", lambda series: matrix)
    monkeypatch.setattr(
        tier_report, "load_equivalence_bound", lambda name: (3.0, 5.0))
    kept = [cell for cell in matrix if cell["eval_language"] not in skip_langs]
    _write_tier2_exports(tmp_path, "mini", kept)
    result = main([
        "--log-root", str(tmp_path), "--series", "mini",
        "--output-dir", str(out), "--draws", "100", *argv,
    ])
    return result, out


def test_main_tier0_default_path_unchanged(tmp_path, monkeypatch):
    result, out = _run_tier2_main(tmp_path, monkeypatch, [])
    assert result["panel"] is not None
    assert [(row["language"], row["contrast"]) for row in result["family"]] == [
        ("id", "Delta_en"),
    ]
    text = (out / "tier0.md").read_text()
    assert "Replicate rule" in text
    provenance = json.loads((out / "provenance.json").read_text())
    assert provenance["params"]["tier"] == 0
    assert provenance["params"]["parked_trains"] == []


def test_main_tier2_reports_full_family(tmp_path, monkeypatch):
    result, out = _run_tier2_main(tmp_path, monkeypatch, ["--tier", "2"])
    assert result["panel"] is None
    assert [(row["language"], row["contrast"]) for row in result["family"]] == [
        ("id", "Delta_en"), ("bjn", "Delta_en"), ("bjn", "Delta_id"),
    ]
    text = (out / "tier2.md").read_text()
    assert "applied once" in text
    assert "Replicate rule" not in text
    assert "provisional languages in the family" in text
    assert "['bjn']" in text
    provenance = json.loads((out / "provenance.json").read_text())
    assert provenance["params"]["tier"] == 2
    assert provenance["params"]["parked_trains"] == []
    assert provenance["params"]["provisional_in_family"] == ["bjn"]


def test_main_tier2_parked_trains_drop_family_languages(
        tmp_path, monkeypatch, capsys):
    result, out = _run_tier2_main(
        tmp_path, monkeypatch, ["--tier", "2", "--parked-trains", "bjn"])
    assert [(row["language"], row["contrast"]) for row in result["family"]] == [
        ("id", "Delta_en"),
    ]
    assert "have exports on disk" in capsys.readouterr().out
    text = (out / "tier2.md").read_text()
    assert "provisional languages in the family" not in text


def test_main_tier2_parked_missing_exports_warn_but_pass(
        tmp_path, monkeypatch, capsys):
    result, _out = _run_tier2_main(
        tmp_path, monkeypatch, ["--tier", "2", "--parked-trains", "bjn"],
        skip_langs=("bjn",))
    assert [(row["language"], row["contrast"]) for row in result["family"]] == [
        ("id", "Delta_en"),
    ]
    assert "missing export.json" in capsys.readouterr().out


def test_main_tier2_rejects_unknown_parked_and_tier1(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="outside cleared"):
        _run_tier2_main(
            tmp_path, monkeypatch, ["--tier", "2", "--parked-trains", "xx"])
    with pytest.raises(ValueError, match="park native trains only"):
        _run_tier2_main(
            tmp_path, monkeypatch, ["--tier", "2", "--parked-trains", "id"])
    with pytest.raises(ValueError, match="--tier takes 0 or 2"):
        _run_tier2_main(tmp_path, monkeypatch, ["--tier", "1"])


def test_main_tier0_rejects_parked_trains(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="tier-0 family is preregistered"):
        _run_tier2_main(tmp_path, monkeypatch, ["--parked-trains", "bjn"])


def test_main_tier2_missing_unparked_family_cells_raise(
        tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="family cells missing replicates"):
        _run_tier2_main(tmp_path, monkeypatch, ["--tier", "2"],
                        skip_langs=("bjn",))


def test_family_languages_filter_unbought_tiers():
    from pipeline.evals.tier_report import cleared_at_tier

    series = {
        **_series(),
        "tiers": {"languages": {"bjn": 2}},
    }
    series["analysis"] = {
        "floor_cleared": ["en", "id", "jv", "bjn"],
    }
    assert cleared_at_tier(series, 0) == ["en", "id", "jv"]
    assert cleared_at_tier(series, 1) == ["en", "id", "jv"]
    assert cleared_at_tier(series, 2) == ["en", "id", "jv", "bjn"]
    delta_en, delta_id = family_languages(series, 2)
    assert delta_en == ["id", "jv", "bjn"]
    assert delta_id == ["jv", "bjn"]


def test_require_family_coverage_fails_loudly():
    require_family_coverage(_cells(), "gsm8k", ["id", "jv"], ["jv"], [1, 2, 3])
    cells = _cells()
    del cells[("gsm8k", "jv", "indonesian_anchor", 2, None)]
    with pytest.raises(ValueError, match="jv/indonesian_anchor"):
        require_family_coverage(cells, "gsm8k", ["id", "jv"], ["jv"], [1, 2, 3])


def test_primary_contrasts_anchor_minus_native():
    contrasts = primary_contrasts(_cells(), "gsm8k", ["id", "jv"], ["jv"], 500, 47)
    assert [(c["language"], c["kind"]) for c in contrasts] == [
        ("id", "Delta_en"), ("jv", "Delta_en"), ("jv", "Delta_id")]
    assert contrasts[0]["estimate"] == pytest.approx(-10.0)
    family = summarize_primary_family(contrasts, 3.0)
    assert len(family) == 3
    assert family[0]["difference"] == "different"
    assert family[0]["language"] == "id"


def test_equivalence_verdicts():
    tiny = [
        {"benchmark": "gsm8k", "language": "id", "kind": "Delta_en",
         "estimate": 0.5, "lo95": -1.0, "hi95": 2.0, "lo90": -0.5,
         "hi90": 1.5, "p_difference": 0.4},
    ]
    assert summarize_primary_family(tiny, 3.0)[0]["equivalence"] == "equivalent"
    wide = [dict(tiny[0], lo95=-5.0, hi95=5.0, lo90=-4.0, hi90=4.0)]
    assert summarize_primary_family(wide, 3.0)[0]["equivalence"] == "undetermined"


def test_replicate_panel_pools_with_paired_q():
    panel = replicate_panel(_cells(), "gsm8k", ["en", "id", "jv"], ["id", "jv"], ["jv"])
    assert panel["df"] == 6  # 3 languages x (3 - 1)
    assert panel["s_r"] > 0  # varying replicates
    assert 0 < panel["q"] <= 1.0
    assert panel["n"] == 200
    # At n=200 the item floor alone (6.3pts) exceeds the 5pt target: pause.
    assert panel["paused"] and panel["k"] is None


def test_contrast_discordance_uses_shared_items():
    q, n = contrast_discordance(_cells(), "gsm8k", "id", "native", "english_anchor")
    assert n == 200
    assert q == pytest.approx(0.1)


def test_resolve_log_series_routes_twins():
    assert resolve_log_series("new", "old", [0, 1, 2, 3], 2) == "old"
    assert resolve_log_series("new", "old", [0, 1, 2, 3], 0) == "old"
    assert resolve_log_series("new", "old", [0, 1, 2, 3], 4) == "new"
    assert resolve_log_series("new", None, [], 2) == "new"


def test_load_tier_exports_pools_twin_tree(tmp_path, monkeypatch, recwarn):
    def _export(path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"samples": _samples([1.0, 0.0])}))

    twin_dir = tmp_path / "old" / "gsm8k" / "en" / "native" / "primary-r1"
    _export(twin_dir / "export.json")
    own_dir = tmp_path / "new" / "gsm8k" / "en" / "native" / "primary-r4"
    _export(own_dir / "export.json")

    def _cell(rep, condition="native"):
        return {
            "tier": 0, "benchmark": "gsm8k", "base_role": "primary",
            "eval_language": "en", "condition": condition,
            "replicate": rep, "eval_variant": None,
        }

    base_dir = tmp_path / "old" / "gsm8k" / "en" / "base" / "primary-r0"
    _export(base_dir / "export.json")
    monkeypatch.setattr(tier_report, "load_series", lambda name: {"series": name})
    monkeypatch.setattr(
        tier_report, "expand_matrix",
        lambda series: [_cell(1), _cell(4), _cell(0, "base")])
    cells, sources, missing, excluded = load_tier_exports(
        str(tmp_path), "new", 0, "gsm8k", "primary",
        twin_series="old", twin_replicates=[0, 1],
    )
    assert not missing
    assert excluded == []
    assert not [w for w in recwarn.list if "own-tree export" in str(w.message)]
    assert sorted(cells) == [
        ("gsm8k", "en", "base", 0, None),
        ("gsm8k", "en", "native", 1, None),
        ("gsm8k", "en", "native", 4, None),
    ]
    assert str(twin_dir / "export.json") in sources
    assert str(own_dir / "export.json") in sources
    assert str(base_dir / "export.json") in sources


def test_load_tier_exports_warns_on_twin_shadowing(tmp_path, monkeypatch):
    def _export(path, values):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"samples": _samples(values)}))

    twin_dir = tmp_path / "old" / "gsm8k" / "en" / "native" / "primary-r1"
    _export(twin_dir / "export.json", [1.0, 0.0])
    own_dir = tmp_path / "new" / "gsm8k" / "en" / "native" / "primary-r1"
    _export(own_dir / "export.json", [0.0, 0.0])

    def _cell():
        return {
            "tier": 0, "benchmark": "gsm8k", "base_role": "primary",
            "eval_language": "en", "condition": "native",
            "replicate": 1, "eval_variant": None,
        }

    monkeypatch.setattr(tier_report, "load_series", lambda name: {"series": name})
    monkeypatch.setattr(tier_report, "expand_matrix", lambda series: [_cell()])
    with pytest.warns(UserWarning, match="own-tree export; the twin wins"):
        cells, _sources, missing, _excluded = load_tier_exports(
            str(tmp_path), "new", 0, "gsm8k", "primary",
            twin_series="old", twin_replicates=[1],
        )
    assert not missing
    kept = cells[("gsm8k", "en", "native", 1, None)]
    assert [row["scores"]["match"] for row in kept] == [1.0, 0.0]


def test_load_tier_exports_rejects_unpaired_twin_args(tmp_path):
    with pytest.raises(ValueError, match="vice versa"):
        load_tier_exports(
            str(tmp_path), "new", 0, "gsm8k", "primary",
            twin_series="old", twin_replicates=None,
        )
    with pytest.raises(ValueError, match="vice versa"):
        load_tier_exports(
            str(tmp_path), "new", 0, "gsm8k", "primary",
            twin_series=None, twin_replicates=[1],
        )


def test_load_tier_exports_excludes_shared_keys(tmp_path, monkeypatch):
    for train in ("id", "jv"):
        path = (
            tmp_path / "new" / "gsm8k" / "en" / f"regression-{train}"
            / "primary-r1" / "export.json"
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"samples": _samples([1.0, 0.0])}))

    def _cell(train):
        return {
            "tier": 0, "benchmark": "gsm8k", "base_role": "primary",
            "eval_language": "en", "condition": "regression",
            "replicate": 1, "eval_variant": None, "train_language": train,
        }

    monkeypatch.setattr(tier_report, "load_series", lambda name: {"series": name})
    monkeypatch.setattr(
        tier_report, "expand_matrix",
        lambda series: [_cell("id"), _cell("jv")])
    cells, sources, missing, excluded = load_tier_exports(
        str(tmp_path), "new", 0, "gsm8k", "primary")
    assert not missing
    assert cells == {}  # shared keys leave the analysis dict: fail loud
    assert excluded == [("gsm8k", "en", "regression", 1, None)]
    assert len(sources) == 2  # both trains stay in provenance
    with pytest.raises(ValueError, match="no cells for"):
        cell_runs(cells, "gsm8k", "en", "regression")


def test_load_tier_exports_excludes_lone_survivor(tmp_path, monkeypatch):
    path = (
        tmp_path / "new" / "gsm8k" / "en" / "regression-id"
        / "primary-r1" / "export.json"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"samples": _samples([1.0, 0.0])}))

    def _cell(train):
        return {
            "tier": 0, "benchmark": "gsm8k", "base_role": "primary",
            "eval_language": "en", "condition": "regression",
            "replicate": 1, "eval_variant": None, "train_language": train,
        }

    monkeypatch.setattr(tier_report, "load_series", lambda name: {"series": name})
    monkeypatch.setattr(
        tier_report, "expand_matrix",
        lambda series: [_cell("id"), _cell("jv")])
    cells, sources, missing, excluded = load_tier_exports(
        str(tmp_path), "new", 0, "gsm8k", "primary")
    assert cells == {}  # the lone survivor stays out: design-shared
    assert excluded == [("gsm8k", "en", "regression", 1, None)]
    assert len(sources) == 1
    assert len(missing) == 1  # the jv export is still reported missing


def test_main_rejects_unpaired_twin_flags():
    with pytest.raises(ValueError, match="vice versa"):
        main(["--twin-series", "s01b_language_medium"])
    with pytest.raises(ValueError, match="vice versa"):
        main(["--twin-replicates", "1,2,3"])


def test_main_rejects_non_integer_twin_replicates():
    with pytest.raises(ValueError, match="comma-separated ints"):
        main(["--twin-series", "s01b_language_medium",
              "--twin-replicates", "a,b"])


def test_main_rejects_twin_replicates_outside_matrix():
    with pytest.raises(ValueError, match="outside"):
        main(["--series", "s01c_language_medium",
              "--twin-series", "s01b_language_medium",
              "--twin-replicates", "0,1,9"])


def test_main_fails_loud_on_twin_missing_cells(tmp_path):
    with pytest.raises(ValueError, match="needs every tier cell present"):
        main(["--log-root", str(tmp_path),
              "--series", "s01c_language_medium",
              "--twin-series", "s01b_language_medium",
              "--twin-replicates", "0,1,2,3"])


def _design(seeds, bound=3.0):
    from omegaconf import OmegaConf

    return OmegaConf.create({
        "analysis": {"equivalence_bound_points": bound},
        "conditions": {"native": {"train": "same"}},
        "generation": {"temperature": 0.0},
        "sft": {
            "hyperparams": {"learning_rate": 0.0002}, "solutions": True,
            "solutions_suffix": "-rft", "min_coverage": 0.35,
            "seeds": seeds,
        },
    })


def test_check_twin_design_accepts_identical_design(monkeypatch):
    monkeypatch.setattr(
        tier_report, "load_series", lambda name: _design([11, 22, 33]))
    check_twin_design(_design([11, 22, 33, 44]), "twin", [0, 1, 2, 3])


def test_check_twin_design_ignores_floor_cleared_growth(monkeypatch):
    series = _design([11, 22, 33, 44])
    twin = _design([11, 22, 33])
    series["analysis"]["floor_cleared"] = ["en", "id", "bjn"]
    twin["analysis"]["floor_cleared"] = ["en", "id"]
    monkeypatch.setattr(tier_report, "load_series", lambda name: twin)
    check_twin_design(series, "twin", [0, 1, 2, 3])


def test_check_twin_design_refuses_foreign_tree(monkeypatch):
    series = _design([11, 22, 33, 44])
    monkeypatch.setattr(
        tier_report, "load_series", lambda name: _design([11, 22, 33], bound=5.0))
    with pytest.raises(ValueError, match="series.analysis"):
        check_twin_design(series, "twin", [1, 2, 3])
    monkeypatch.setattr(
        tier_report, "load_series", lambda name: _design([11, 22, 99]))
    with pytest.raises(ValueError, match="seed mismatch at replicate 3"):
        check_twin_design(series, "twin", [1, 2, 3])
    monkeypatch.setattr(tier_report, "load_series", lambda name: _design([11]))
    with pytest.raises(ValueError, match="seed mismatch at replicate 2"):
        check_twin_design(series, "twin", [1, 2])


def test_check_twin_design_refuses_block_mismatches(monkeypatch):
    series = _design([11, 22, 33, 44])

    def _refuses(mutator, match):
        twin = _design([11, 22, 33, 44])
        mutator(twin)
        monkeypatch.setattr(tier_report, "load_series", lambda name: twin)
        with pytest.raises(ValueError, match=match):
            check_twin_design(series, "twin", [1, 2, 3])

    _refuses(
        lambda twin: twin["conditions"].update({"pooled": {"train": "all"}}),
        "series.conditions")
    _refuses(
        lambda twin: twin["generation"].update({"temperature": 0.7}),
        "series.generation")
    _refuses(
        lambda twin: twin["sft"]["hyperparams"].update({"learning_rate": 0.001}),
        "series.sft.hyperparams")
    _refuses(
        lambda twin: twin["sft"].update({"solutions": False}),
        "series.sft.solutions")
    _refuses(
        lambda twin: twin["sft"].update({"solutions_suffix": "-solutions"}),
        "series.sft.solutions_suffix")
    _refuses(
        lambda twin: twin["sft"].update({"min_coverage": 0.5}),
        "series.sft.min_coverage")


def test_main_pools_twin_tree_end_to_end(tmp_path):
    from pathlib import Path

    from pipeline.evals.run_cells import cell_log_dir
    from pipeline.evals.tier_report import resolve_log_series
    from src.utils.registry import expand_matrix, load_series

    series = load_series("s01c_language_medium")
    written = 0
    for cell in expand_matrix(series):
        if (cell["tier"] != 0 or cell["benchmark"] != "gsm8k"
                or cell["base_role"] != "primary"):
            continue
        log_series = resolve_log_series(
            series["series"], "s01b_language_medium", [0, 1, 2, 3],
            cell["replicate"])
        export = Path(cell_log_dir(str(tmp_path), log_series, cell)) / "export.json"
        export.parent.mkdir(parents=True, exist_ok=True)
        rep = cell["replicate"]
        values = [1.0 if (i + rep) % 3 else 0.0 for i in range(60)]
        export.write_text(json.dumps({"samples": _samples(values)}))
        written += 1
    assert written == 210
    out = tmp_path / "report"
    result = main(["--log-root", str(tmp_path),
                   "--series", "s01c_language_medium",
                   "--twin-series", "s01b_language_medium",
                   "--twin-replicates", "0,1,2,3",
                   "--output-dir", str(out),
                   "--draws", "200", "--seed", "47"])
    assert len(result["family"]) == 7
    page = (out / "tier0.md").read_text()
    assert ("pooled with s01b_language_medium twins for replicates [0, 1, 2, 3] "
            "(r0 base cells ride the twin tree)") in page
    provenance = json.loads((out / "provenance.json").read_text())
    assert provenance["params"]["twin_series"] == "s01b_language_medium"
    assert provenance["params"]["twin_replicates"] == [0, 1, 2, 3]
    assert len(provenance["logs"]) == 210
    paths = [entry["path"] for entry in provenance["logs"]]
    assert any("s01b_language_medium" in path for path in paths)
    assert any("s01c_language_medium" in path for path in paths)
    assert sorted(
        tuple(key) for key in provenance["params"]["excluded_shared_keys"]
    ) == [
        ("gsm8k", "en", "regression", rep, None) for rep in range(1, 9)
    ]
