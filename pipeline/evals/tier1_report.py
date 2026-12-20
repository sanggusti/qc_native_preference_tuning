"""Assemble the tier-1 report: method block plus contrast block (S01c).

Exploratory per methodology 10.3 (one BH family, labelled exploratory):
per-language KTO/DPO-sigmoid native cells against the pooled RFT-SFT
reference, the English cost of each method checkpoint, the contrast
cells, and the E7 sign/rank reading per 10.4. Tier-0 reference cells
ride the twin pool; tier-1 cells are fresh. No hand numbers: methods,
languages, floors, replicates and the contrast role derive from the
series file; --methods/--parked-trains scope the buy explicitly and are
recorded in provenance.

--tier 2 scopes the same exploratory machinery to the languages bought
at tier 2 (a separate BH family; the tier-1 families stay committed):
method and regression cells load at tier 2, the RFT-SFT reference
merges the twin-pooled tier-0 cells with the tier-2 native/base cells,
and the contrast block plus E7 are skipped (no contrast cells exist
for tier-2 languages; E7 already reported at tier 1).
"""

from __future__ import annotations

import argparse
import itertools
import json
import statistics
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.evals.run_cells import cell_log_dir  # noqa: E402
from pipeline.evals.tier_report import (  # noqa: E402
    CellKey,
    cell_runs,
    check_twin_design,
    cleared_at_tier,
    load_tier_exports,
    merge_tier_cells,
)
from src.analysis import baseline as base  # noqa: E402
from src.analysis import inference as inf  # noqa: E402
from src.analysis import report as rep  # noqa: E402
from src.utils.registry import expand_matrix, load_series  # noqa: E402


def derive_methods(series: Any) -> dict[str, dict[str, str]]:
    """Method slug -> native/regression conditions from the series design.

    A method is any tier-1 native_* train condition beyond the sft cell
    (native_contrast); eval variants (native_pro1) are not methods. Its
    regression partner is regression_<slug> when the series defines it.
    New methods join by adding conditions.
    """
    conditions = series.get("conditions", {}) or {}
    methods: dict[str, dict[str, str]] = {}
    for name, spec in conditions.items():
        if not name.startswith("native_") or name == "native_contrast":
            continue
        if (spec or {}).get("eval_variant") or (spec or {}).get("tier", 1) != 1:
            continue
        slug = name[len("native_"):]
        reg = f"regression_{slug}"
        methods[slug] = {
            "native": name,
            "regression": reg if reg in conditions else "",
        }
    return methods


def derive_contrast_role(series: Any, base_role: str) -> str:
    """The non-primary base key (the two-base identification design)."""
    others = [key for key in (series.get("base_models", {}) or {}) if key != base_role]
    if len(others) != 1:
        raise ValueError(f"need exactly one contrast base, got {others}")
    return others[0]


def cleared_languages(series: Any, tier: int = 1) -> list[str]:
    """Phase-2 cleared languages bought at or below one tier."""
    return cleared_at_tier(series, tier)


def method_languages(
    series: Any, tier: int, parked: set[str]
) -> list[str]:
    """Method languages for one tier report (series order, parked dropped).

    Tier 1 covers every cleared language at or below tier 1 (the method
    buy lands on tier-0 languages); tier 2 covers only the languages
    bought at tier 2, so the tier-1 BH families stay committed.
    """
    if tier == 2:
        bought = [
            lang for lang in cleared_at_tier(series, 2)
            if lang not in cleared_at_tier(series, 1)
        ]
    else:
        bought = cleared_at_tier(series, tier)
    return [lang for lang in bought if lang not in parked]


def floor_pins(series: Any, benchmark: str) -> dict[str, float]:
    """Per-language floor pins for one benchmark (may be empty)."""
    floor = (series.get("analysis", {}) or {}).get("floor", {}) or {}
    return dict(floor.get(benchmark, {}) or {})


def load_regression_runs(
    log_root: str,
    series_name: str,
    tier: int,
    benchmark: str,
    base_role: str,
    condition: str,
) -> tuple[dict[tuple[str, int], list[float]], list[str]]:
    """Item values per (train language, replicate) for a regression condition.

    The shared CellKey keeps one train per key, so per-train costs load
    each train's own export directly instead of going through the pool.
    """
    series = load_series(series_name)
    runs: dict[tuple[str, int], list[float]] = {}
    missing: list[str] = []
    eval_langs: set[str] = set()
    for cell in expand_matrix(series):
        if (
            cell["tier"] != tier
            or cell["benchmark"] != benchmark
            or cell["base_role"] != base_role
            or cell["condition"] != condition
            or cell.get("eval_variant")
        ):
            continue
        eval_langs.add(cell["eval_language"])
        log_dir = cell_log_dir(log_root, series["series"], cell)
        export_path = Path(log_dir) / "export.json"
        if not export_path.exists():
            missing.append(log_dir)
            continue
        with open(export_path, encoding="utf-8") as handle:
            samples = json.load(handle)["samples"]
        scorer = base.primary_scorer(samples)
        runs[(cell["train_language"], cell["replicate"])] = base.score_values(
            samples, scorer)
    if len(eval_langs) > 1:
        raise ValueError(
            f"{condition} spans eval languages {sorted(eval_langs)}")
    return runs, missing


def ordered_runs(
    reg_runs: dict[tuple[str, int], list[float]], train: str
) -> list[list[float]]:
    """Per-replicate value lists for one train language, ordered by replicate."""
    reps = sorted(rep for (lang, rep) in reg_runs if lang == train)
    return [reg_runs[(train, rep)] for rep in reps]


def require_tier1_coverage(
    cells_primary: dict[CellKey, list[dict[str, Any]]],
    cells_contrast: dict[CellKey, list[dict[str, Any]]],
    cells_ref: dict[CellKey, list[dict[str, Any]]],
    reg_runs: dict[str, dict[tuple[str, int], list[float]]],
    methods: dict[str, dict[str, str]],
    method_langs: list[str],
    cleared: list[str],
    replicates: list[int],
    benchmark: str,
    series: Any,
    tier: int = 1,
) -> None:
    """Fail loudly when a scoped tier cell lacks any replicate.

    Tier 2 checks the method, regression and RFT-SFT reference cells
    only; the contrast block does not exist for tier-2 languages.
    """

    def have(cells: dict[CellKey, list[dict[str, Any]]], lang: str, cond: str) -> set[int]:
        return {
            rep
            for (bench, lang2, cond2, rep, variant) in cells
            if bench == benchmark and lang2 == lang and cond2 == cond
            and variant is None
        }

    gaps: dict[str, list[int]] = {}
    for conds in methods.values():
        for lang in method_langs:
            missing = set(replicates) - have(cells_primary, lang, conds["native"])
            if missing:
                gaps[f"{lang}/{conds['native']}"] = sorted(missing)
            if conds["regression"]:
                have_reg = {
                    rep for (lang2, rep) in reg_runs.get(conds["regression"], {})
                    if lang2 == lang
                }
                if set(replicates) - have_reg:
                    gaps[f"{lang}/{conds['regression']}"] = sorted(
                        set(replicates) - have_reg)
    ref_langs = method_langs if tier == 2 else cleared
    for lang in ref_langs:
        missing = set(replicates) - have(cells_ref, lang, "native")
        if missing:
            gaps[f"{lang}/native"] = sorted(missing)
        if 0 not in have(cells_ref, lang, "base"):
            gaps[f"{lang}/base"] = [0]
    if tier == 1:
        for lang in cleared:
            missing = set(replicates) - have(
                cells_contrast, lang, "native_contrast")
            if missing:
                gaps[f"{lang}/native_contrast"] = sorted(missing)
            if 0 not in have(cells_contrast, lang, "base_contrast"):
                gaps[f"{lang}/base_contrast"] = [0]
        anchor_expected: dict[str, set[int]] = {}
        for cell in expand_matrix(series):
            if (
                cell["tier"] != 1 or cell["benchmark"] != benchmark
                or cell["condition"] != "english_anchor_contrast"
            ):
                continue
            anchor_expected.setdefault(cell["eval_language"], set()).add(
                cell["replicate"])
        for lang, expected in anchor_expected.items():
            missing = set(expected) - have(
                cells_contrast, lang, "english_anchor_contrast")
            if missing:
                gaps[f"{lang}/english_anchor_contrast"] = sorted(missing)
    if gaps:
        raise ValueError(
            f"tier-{tier} cells missing replicates (rerun the sweep): {gaps}")


def method_contrasts(
    cells_method: dict[CellKey, list[dict[str, Any]]],
    cells_ref: dict[CellKey, list[dict[str, Any]]],
    benchmark: str,
    methods: dict[str, dict[str, str]],
    method_langs: list[str],
    n_draws: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Method-minus-RFT-SFT native contrasts in points (exploratory)."""
    out = []
    for slug, conds in methods.items():
        for lang in method_langs:
            label = f"{slug}-sft({lang})"
            method, _ = cell_runs(cells_method, benchmark, lang, conds["native"])
            ref, _ = cell_runs(cells_ref, benchmark, lang, "native")
            boot = inf.two_level_bootstrap(
                method, ref, n_draws=n_draws,
                seed=inf.contrast_seed(seed, label))
            out.append({
                "label": label, "language": lang,
                "method": slug, "kind": "method-vs-sft",
                "estimate": boot["estimate"] * 100,
                "lo95": boot["lo95"] * 100, "hi95": boot["hi95"] * 100,
                "p": boot["p_two_sided"], "family": "exploratory (BH)",
            })
    return out


def regression_contrasts(
    reg_runs: dict[str, dict[tuple[str, int], list[float]]],
    base_anchor: list[float],
    anchor_train: str,
    methods: dict[str, dict[str, str]],
    method_langs: list[str],
    n_draws: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Anchor-language cost of each method checkpoint vs the base (points)."""
    out = []
    for slug, conds in methods.items():
        if not conds["regression"]:
            continue
        for lang in method_langs:
            label = f"{anchor_train}-cost:{slug}({lang})"
            runs = ordered_runs(reg_runs[conds["regression"]], lang)
            boot = inf.two_level_bootstrap(
                runs, [base_anchor], n_draws=n_draws,
                seed=inf.contrast_seed(seed, label))
            out.append({
                "label": label, "language": lang,
                "method": slug, "kind": "english-cost",
                "estimate": boot["estimate"] * 100,
                "lo95": boot["lo95"] * 100, "hi95": boot["hi95"] * 100,
                "p": boot["p_two_sided"], "family": "exploratory (BH)",
            })
    return out


def bh_adjusted_per_language(
    contrasts: list[dict[str, Any]], method_langs: list[str]
) -> list[float]:
    """BH adjustment with one family per bought language (tier-2 methods).

    A newly unparked language must not recompute committed per-language
    verdicts (bjn BH-4): each language's contrasts adjust within their
    own family. Order of the returned p-values matches the input rows.
    """
    adjusted = [float("nan")] * len(contrasts)
    for lang in method_langs:
        idx = [i for i, row in enumerate(contrasts)
               if row["language"] == lang]
        for i, value in zip(
            idx, inf.bh_adjusted([contrasts[i]["p"] for i in idx]),
            strict=True,
        ):
            adjusted[i] = value
    uncovered = [row["label"] for row, value in zip(contrasts, adjusted, strict=True)
                 if value != value]
    assert not uncovered, f"contrasts outside every BH family: {uncovered}"
    return adjusted


def e7_inputs(
    cells_ref: dict[CellKey, list[dict[str, Any]]],
    cells_contrast: dict[CellKey, list[dict[str, Any]]],
    benchmark: str,
    cleared: list[str],
    floors: dict[str, float],
    n_draws: int,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    """Primary pairwise gaps plus contrast-base signs for the E7 rule.

    Gaps qualify per 10.4 (Holm-adjusted p below 0.05 with an interval
    excluding zero, both languages above floor on both bases); tau runs
    over the qualifying gaps among the cleared languages. Languages
    without a pinned floor auto-pass the floor leg.
    """
    pairs = list(itertools.combinations(cleared, 2))
    boots = []
    for pos, (lang_a, lang_b) in enumerate(pairs):
        runs_a, _ = cell_runs(cells_ref, benchmark, lang_a, "native")
        runs_b, _ = cell_runs(cells_ref, benchmark, lang_b, "native")
        boots.append(inf.two_level_bootstrap(
            runs_a, runs_b, n_draws=n_draws, seed=seed + pos))
    p_holm = inf.holm_adjusted([boot["p_two_sided"] for boot in boots])

    def base_acc(cells: dict[CellKey, list[dict[str, Any]]], lang: str, cond: str) -> float:
        runs, _ = cell_runs(cells, benchmark, lang, cond)
        return statistics.fmean([value for run in runs for value in run])

    gaps = []
    for (lang_a, lang_b), boot, p_adj in zip(pairs, boots, p_holm, strict=True):
        above_floor = all(
            base_acc(cells_ref, lang, "base") > floors.get(lang, -1.0)
            and base_acc(cells_contrast, lang, "base_contrast") > floors.get(lang, -1.0)
            for lang in (lang_a, lang_b)
        )
        gaps.append({
            "label": f"{lang_a}-{lang_b}",
            "estimate": boot["estimate"],
            "interval_excludes_zero": boot["lo95"] > 0 or boot["hi95"] < 0,
            "above_floor_both": above_floor,
            "p_holm": p_adj,
            "qualifies": bool(
                p_adj < 0.05 and (boot["lo95"] > 0 or boot["hi95"] < 0)
                and above_floor),
        })
    signs = {}
    for lang_a, lang_b in pairs:
        runs_a, _ = cell_runs(cells_contrast, benchmark, lang_a, "native_contrast")
        runs_b, _ = cell_runs(cells_contrast, benchmark, lang_b, "native_contrast")
        mean = (
            statistics.fmean([v for run in runs_a for v in run])
            - statistics.fmean([v for run in runs_b for v in run]))
        signs[f"{lang_a}-{lang_b}"] = mean
    return gaps, signs


def language_mean(
    cells: dict[CellKey, list[dict[str, Any]]],
    benchmark: str,
    eval_language: str,
    condition: str,
) -> float:
    """Pooled mean over every replicate of one cell."""
    runs, _ = cell_runs(cells, benchmark, eval_language, condition)
    return statistics.fmean([value for run in runs for value in run])


def cell_table(
    cells: dict[CellKey, list[dict[str, Any]]],
    benchmark: str,
    entries: list[tuple[str, str]],
    n_draws: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Pooled accuracy rows for (eval language, condition) entries."""
    rows = []
    for lang, cond in entries:
        try:
            runs, _ = cell_runs(cells, benchmark, lang, cond)
        except ValueError:
            continue
        flat = [value for run in runs for value in run]
        summary = base.cell_summary(flat, n_draws, seed)
        rows.append({
            "language": lang, "condition": cond,
            "replicates": len(runs), "n": int(summary["n"]),
            "accuracy": round(summary["accuracy"], 4),
            "lo95": round(summary["lo95"], 4), "hi95": round(summary["hi95"], 4),
            "wilson_lo": round(summary["wilson_lo"], 4),
            "wilson_hi": round(summary["wilson_hi"], 4),
        })
    return rows


def parse_csv_list(raw: str) -> list[str]:
    """Comma-separated CLI list (empty string means unscoped)."""
    return [piece.strip() for piece in raw.split(",") if piece.strip()]


def fmt_p(value: float) -> str:
    """Four-decimal p-value, flooring tiny values instead of printing 0.0."""
    return "<0.0001" if value < 0.0001 else f"{value:.4f}"


def scoped_conditions(
    methods: dict[str, dict[str, str]],
) -> set[str]:
    """Condition names the scoped report reads (for the missing warning)."""
    conds = {
        "native_contrast", "english_anchor_contrast", "base_contrast",
        "native", "base",
    }
    for spec in methods.values():
        conds.add(spec["native"])
        if spec["regression"]:
            conds.add(spec["regression"])
    return conds


def filter_scoped_missing(missing: list[str], scoped: set[str]) -> list[str]:
    """Missing exports under scoped conditions (unscoped buys stay quiet)."""
    out = []
    for log_dir in missing:
        segment = Path(log_dir).parts[-2]
        if any(segment == cond or segment.startswith(cond + "-") for cond in scoped):
            out.append(log_dir)
    return out


def main(argv: list[str] | None = None) -> dict[str, Any]:
    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env", override=False)
    parser = argparse.ArgumentParser(description="Assemble the tier-1 report.")
    parser.add_argument("--log-root", default="logs")
    parser.add_argument("--series", default="s01c_language_medium")
    parser.add_argument("--benchmark", default="gsm8k")
    parser.add_argument("--base-role", default="primary")
    parser.add_argument("--tier", type=int, default=1)
    parser.add_argument("--methods", default="")
    parser.add_argument("--parked-trains", default="")
    parser.add_argument("--twin-series", default=None)
    parser.add_argument("--twin-replicates", default="")
    parser.add_argument("--output-dir", default="results/tier1")
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=47)
    args = parser.parse_args(argv)
    if args.tier not in (1, 2):
        raise ValueError("--tier takes 1 or 2 (0 has the matrix driver)")

    try:
        twin_reps = (
            [int(piece) for piece in args.twin_replicates.split(",") if piece.strip()]
            if args.twin_replicates.strip()
            else []
        )
    except ValueError:
        raise ValueError(
            "--twin-replicates must be comma-separated ints") from None
    if bool(args.twin_series) != bool(twin_reps):
        raise ValueError("--twin-series needs --twin-replicates and vice versa")
    series = load_series(args.series)
    allowed = set(series["replicates"]) | {0}
    if unknown := [rep for rep in twin_reps if rep not in allowed]:
        raise ValueError(
            f"--twin-replicates {unknown} outside {sorted(allowed)}")
    if args.twin_series:
        check_twin_design(series, args.twin_series, twin_reps)
    contrast_role = derive_contrast_role(series, args.base_role)
    all_methods = derive_methods(series)
    wanted = parse_csv_list(args.methods) or sorted(all_methods)
    if unknown_methods := [slug for slug in wanted if slug not in all_methods]:
        raise ValueError(f"--methods {unknown_methods} not in the series design")
    methods = {slug: all_methods[slug] for slug in wanted}
    parked = set(parse_csv_list(args.parked_trains))
    cleared = cleared_languages(series, args.tier)
    if unknown_langs := [lang for lang in parked if lang not in cleared]:
        raise ValueError(f"--parked-trains {unknown_langs} not cleared languages")
    method_langs = method_languages(series, args.tier, parked)

    cells_method, sources_method, missing_method, excluded_method = load_tier_exports(
        args.log_root, args.series, args.tier, args.benchmark, args.base_role)
    if args.tier == 2:
        cells_contrast: dict[CellKey, list[dict[str, Any]]] = {}
        sources_contrast, missing_contrast, excluded_contrast = [], [], []
        cells0, sources0, missing0, excluded0 = load_tier_exports(
            args.log_root, args.series, 0, args.benchmark, args.base_role,
            twin_series=args.twin_series, twin_replicates=twin_reps)
        cells2, sources2, missing2, excluded2 = load_tier_exports(
            args.log_root, args.series, 2, args.benchmark, args.base_role)
        cells_ref, dupes = merge_tier_cells(cells0, cells2)
        sources_ref = sources0 + sources2
        missing_ref = missing0 + missing2
        excluded_ref = list(dict.fromkeys(excluded0 + excluded2 + dupes))
    else:
        cells_contrast, sources_contrast, missing_contrast, excluded_contrast = load_tier_exports(
            args.log_root, args.series, 1, args.benchmark, contrast_role)
        cells_ref, sources_ref, missing_ref, excluded_ref = load_tier_exports(
            args.log_root, args.series, 0, args.benchmark, args.base_role,
            twin_series=args.twin_series, twin_replicates=twin_reps)
    sources = sources_method + sources_contrast + sources_ref
    missing = missing_method + missing_contrast + missing_ref
    excluded = list(dict.fromkeys(
        excluded_method + excluded_contrast + excluded_ref))
    reg_runs: dict[str, dict[tuple[str, int], list[float]]] = {}
    for conds in methods.values():
        if not conds["regression"]:
            continue
        runs, reg_missing = load_regression_runs(
            args.log_root, args.series, args.tier, args.benchmark,
            args.base_role, conds["regression"])
        reg_runs[conds["regression"]] = runs
        missing.extend(reg_missing)
    scoped_missing = filter_scoped_missing(
        missing, scoped_conditions(methods))
    if scoped_missing:
        print(f"warning: {len(scoped_missing)} scoped cells missing export.json "
              f"({len(missing) - len(scoped_missing)} unscoped suppressed):")
        for name in scoped_missing:
            print(f"  {name}")
    if not cells_method and not cells_contrast:
        raise ValueError("no tier-1 cells found under the log root")
    require_tier1_coverage(
        cells_method, cells_contrast, cells_ref, reg_runs, methods,
        method_langs, cleared, list(series["replicates"]), args.benchmark,
        series, tier=args.tier)

    anchor_train = str(
        (series.get("conditions", {}) or {}).get("english_anchor", {}).get(
            "train", "en"))
    base_en_runs, _ = cell_runs(cells_ref, args.benchmark, anchor_train, "base")
    base_en = [value for run in base_en_runs for value in run]
    contrasts = method_contrasts(
        cells_method, cells_ref, args.benchmark, methods,
        method_langs, args.draws, args.seed)
    contrasts += regression_contrasts(
        reg_runs, base_en, anchor_train, methods, method_langs,
        args.draws, args.seed)
    if args.tier == 2 and len(method_langs) > 1:
        p_bh = bh_adjusted_per_language(contrasts, method_langs)
    else:
        p_bh = inf.bh_adjusted([row["p"] for row in contrasts])
    for row, adjusted in zip(contrasts, p_bh, strict=True):
        row["p_raw"] = row["p"]
        row["p_bh"] = adjusted
        row["estimate"] = round(row["estimate"], 2)
        row["lo95"] = round(row["lo95"], 2)
        row["hi95"] = round(row["hi95"], 2)
        del row["p"]
    if args.tier == 1:
        gaps, signs = e7_inputs(
            cells_ref, cells_contrast, args.benchmark, cleared,
            floor_pins(series, args.benchmark), args.draws, args.seed)
        verdict: dict[str, Any] | None = inf.e7_verdict(
            [gap for gap in gaps if gap["qualifies"]], signs)
        lang_tau = inf.kendall_tau(
            [language_mean(cells_ref, args.benchmark, lang, "native")
             for lang in cleared],
            [language_mean(cells_contrast, args.benchmark, lang, "native_contrast")
             for lang in cleared])
        sft_check = [
            cell for cell in expand_matrix(series)
            if cell["tier"] == 1 and cell["condition"] == "sft_check"
            and cell["benchmark"] == args.benchmark
        ]
    else:
        gaps, signs, verdict = [], {}, None

    method_entries = [
        (lang, conds["native"]) for conds in methods.values() for lang in method_langs
    ]
    ref_entries = [
        (lang, "native")
        for lang in (method_langs if args.tier == 2 else cleared)
    ]
    contrast_entries = (
        [(lang, "native_contrast") for lang in cleared]
        + [(lang, "english_anchor_contrast") for lang in cleared]
        + [(lang, "base_contrast") for lang in cleared]
    )
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if args.tier == 2:
        title = (f"# Tier-2 methods report ({args.series} {args.benchmark}, "
                 f"{args.base_role} base)")
        family_note = ("exploratory, one BH family per method language; "
                       "separate from the tier-1 BH families (their verdicts "
                       "stay committed)")
    else:
        title = (f"# Tier-1 report ({args.series} {args.benchmark}, "
                 f"{args.base_role}/{contrast_role} bases)")
        family_note = "exploratory family, one BH correction"
    page = [
        title,
        "",
        f"benchmark {args.benchmark}; methods {sorted(methods)}; "
        f"method languages {method_langs} (parked trains {sorted(parked) or 'none'}); "
        f"replicates {list(series['replicates'])}; draws {args.draws}; "
        f"seed {args.seed}; {family_note}",
        "",
    ]
    if args.twin_series:
        page += [
            f"tier-0 reference cells pooled with {args.twin_series} twins "
            f"for replicates {twin_reps}; series membership per cell "
            f"is in provenance.json",
            "",
        ]
    series_conds = series.get("conditions", {}) or {}
    unbought_arms = (
        sorted(
            f"english_anchor_{slug}"
            for slug in methods
            if f"english_anchor_{slug}" in series_conds
            and not any(
                cond == f"english_anchor_{slug}"
                for (_, _, cond, _, _) in cells_method
            )
        )
        if args.tier == 1
        else []
    )
    if unbought_arms:
        page += [
            f"unpurchased method arms (no checkpoints): "
            f"{', '.join(unbought_arms)}",
            "",
        ]
    page += ["## Method cells vs RFT-SFT reference", ""]
    page.append(rep.render_markdown_table(
        cell_table(cells_method, args.benchmark, method_entries,
                   args.draws, args.seed)
        + cell_table(cells_ref, args.benchmark, ref_entries,
                     args.draws, args.seed),
        ["language", "condition", "replicates", "n", "accuracy",
         "lo95", "hi95", "wilson_lo", "wilson_hi"],
    ))
    page += ["", "## Exploratory contrasts (BH)", ""]
    n_method = sum(1 for row in contrasts if row["kind"] == "method-vs-sft")
    n_cost = len(contrasts) - n_method
    if args.tier == 2 and len(method_langs) > 1:
        fam_line = (
            f"one BH family per method language over {n_method} efficacy "
            f"and {n_cost} anchor-cost contrasts in total; raw p-values "
            f"retained for audit"
        )
    else:
        fam_line = (
            f"one BH family over {n_method} efficacy and {n_cost} "
            f"anchor-cost contrasts; raw p-values retained for audit"
        )
    page += [fam_line, ""]
    page.append(rep.render_markdown_table(
        [
            {**row, "p_raw": fmt_p(row["p_raw"]), "p_bh": fmt_p(row["p_bh"])}
            for row in contrasts
        ],
        ["label", "estimate", "lo95", "hi95", "p_raw", "p_bh", "family"],
    ))
    gap_rows = [
        {
            "gap": gap["label"],
            "primary_estimate": round(gap["estimate"] * 100, 2),
            "p_holm": fmt_p(gap["p_holm"]),
            "qualifies": gap["qualifies"],
            "contrast_sign": round(signs[gap["label"]] * 100, 2),
        }
        for gap in gaps
    ]
    if args.tier == 1:
        page += ["", "## Contrast block", ""]
        page.append(rep.render_markdown_table(
            cell_table(cells_contrast, args.benchmark, contrast_entries,
                       args.draws, args.seed),
            ["language", "condition", "replicates", "n", "accuracy",
             "lo95", "hi95", "wilson_lo", "wilson_hi"],
        ))
        page += ["", "## E7 sign/rank reading (10.4)", ""]
        page.append(rep.render_markdown_table(
            gap_rows,
            ["gap", "primary_estimate", "p_holm", "qualifies", "contrast_sign"]))
        sft_langs = "/".join(
            (series.get("conditions", {}) or {}).get("sft_check", {}).get(
                "eval_languages", [anchor_train]))
        assert verdict is not None
        page += [
            "",
            f"E7 verdict: {verdict['verdict']} "
            f"(n_qualifying={verdict.get('n_qualifying')}); "
            f"language-level Kendall tau over the {len(cleared)} cleared "
            f"languages: {round(lang_tau, 3)} (10.4 bar 0.733 reads as "
            f"at most 1 discordant of 10 pairs at this tier); "
            f"sft_check: {len(sft_check)} cells (coincide with native {sft_langs})",
            "",
        ]
    report_name = "tier1.md" if args.tier == 1 else "tier2_methods.md"
    (out / report_name).write_text("\n".join(page), encoding="utf-8")
    rep.forest_plot(
        [row["label"] for row in contrasts],
        [row["estimate"] for row in contrasts],
        [row["lo95"] for row in contrasts],
        [row["hi95"] for row in contrasts],
        out / "contrasts.png",
        title=(f"Tier-{args.tier} methods exploratory contrasts with 95% "
               f"intervals (accuracy points)")
        if args.tier == 2 else
        "Tier-1 exploratory contrasts with 95% intervals (accuracy points)",
    )
    provenance = base.provenance(sources)
    provenance["params"] = {
        "series": args.series, "benchmark": args.benchmark,
        "base_role": args.base_role, "methods": sorted(methods),
        "parked_trains": sorted(parked),
        "draws": args.draws, "seed": args.seed,
        "twin_series": args.twin_series, "twin_replicates": twin_reps,
        "excluded_shared_keys": [list(key) for key in excluded],
    }
    if args.tier != 1:
        provenance["params"]["tier"] = args.tier
    (out / "provenance.json").write_text(
        json.dumps(provenance, indent=2), encoding="utf-8")
    print(f"wrote {report_name}, contrasts.png, provenance.json to {out}")
    return {"contrasts": contrasts, "gaps": gap_rows, "verdict": verdict}


if __name__ == "__main__":
    main()
