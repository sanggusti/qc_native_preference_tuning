"""Assemble the tier-0 or tier-2 matrix report from sweep exports.

Reads one export.json per tier cell, computes the pre-registered
primary family (Delta_en for the non-English cleared languages,
Delta_id for the pivot languages) with two-level bootstrap intervals,
Holm adjustment and difference plus TOST equivalence verdicts, the
pooled run variance with the 10.5 replicate rule at tier 0 only, and
writes tables, a forest plot and provenance. No hand numbers. Family
composition, bound and languages come from the series file, never
literals.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import warnings
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.evals.run_cells import cell_log_dir  # noqa: E402
from src.analysis import baseline as base  # noqa: E402
from src.analysis import inference as inf  # noqa: E402
from src.analysis import report as rep  # noqa: E402
from src.analysis.equivalence import (  # noqa: E402
    load_equivalence_bound,
    summarize_primary_family,
)
from src.utils.registry import expand_matrix, load_series  # noqa: E402

CellKey = tuple[str, str, str, int, str | None]  # benchmark, eval lang, condition, rep, variant


def resolve_log_series(
    series_name: str,
    twin_series: str | None,
    twin_replicates: list[int],
    replicate: int,
) -> str:
    """Log-tree series for one cell: twin replicates read twin logs.

    A follow-up series that rides another series' cells (S01c tier-0
    r1-r3 on their S01b twins, identical constants and seeds) pools
    both log trees; every other replicate reads its own series.
    """
    if twin_series and replicate in twin_replicates:
        return twin_series
    return series_name


def check_twin_design(series: Any, twin_name: str, twin_reps: list[int]) -> None:
    """Refuse a twin tree whose design constants differ from the series.

    Twin pooling is only valid when the twin ran the identical design:
    same analysis, conditions, decoding and training recipe, with the
    same seeds over the pooled replicates. A populated but foreign
    tree would otherwise pool silently.
    """
    from omegaconf import OmegaConf

    twin = load_series(twin_name)
    for block in ("analysis", "conditions", "generation"):
        mine = OmegaConf.to_container(series[block], resolve=True)
        theirs = OmegaConf.to_container(twin[block], resolve=True)
        if block == "analysis":
            # floor_cleared is a measurement record that grows as tiers buy
            # (tier-2 languages clear after the twin ran); only the math
            # (bound, target, floor/ceiling rules) must match.
            mine = {k: v for k, v in mine.items() if k != "floor_cleared"}
            theirs = {k: v for k, v in theirs.items() if k != "floor_cleared"}
        if mine != theirs:
            raise ValueError(f"twin {twin_name} differs in series.{block}")
    for key in ("hyperparams", "solutions", "solutions_suffix", "min_coverage"):
        if series["sft"][key] != twin["sft"][key]:
            raise ValueError(f"twin {twin_name} differs in series.sft.{key}")
    for twin_rep in twin_reps:
        if twin_rep < 1:
            continue
        mine = list(series["sft"]["seeds"])
        theirs = list(twin["sft"]["seeds"])
        if (twin_rep > len(mine) or twin_rep > len(theirs)
                or mine[twin_rep - 1] != theirs[twin_rep - 1]):
            raise ValueError(
                f"twin {twin_name} seed mismatch at replicate {twin_rep}")


def load_tier_exports(
    log_root: str,
    series_name: str,
    tier: int,
    benchmark: str,
    base_role: str,
    twin_series: str | None = None,
    twin_replicates: list[int] | None = None,
) -> tuple[dict[CellKey, list[dict[str, Any]]], list[str], list[str], list[CellKey]]:
    """Export samples per tier cell plus sources, the missing and excluded lists.

    Twin replicates read the twin series log tree (resolve_log_series).
    Design-shared keys (the regression family varies train language
    outside the key) stay in provenance but are excluded from the
    analysis dict, so a consumer of a shared key fails loud instead of
    silently reading one train language, even when only one of the
    colliding exports is present. Reported cells never share keys.
    """
    if bool(twin_series) != bool(twin_replicates):
        raise ValueError("twin_series needs twin_replicates and vice versa")
    series = load_series(series_name)
    twin_reps = twin_replicates or []
    matching = [
        cell for cell in expand_matrix(series)
        if (cell["tier"] == tier and cell["benchmark"] == benchmark
            and cell["base_role"] == base_role)
    ]
    seen: set[CellKey] = set()
    colliding: set[CellKey] = set()
    for cell in matching:
        key = _cell_key(cell)
        if key in seen:
            colliding.add(key)
        seen.add(key)
    cells: dict[CellKey, list[dict[str, Any]]] = {}
    sources: list[str] = []
    missing: list[str] = []
    excluded: list[CellKey] = []
    for cell in matching:
        key: CellKey = _cell_key(cell)
        log_series = resolve_log_series(
            series["series"], twin_series, twin_reps, cell["replicate"])
        log_dir = cell_log_dir(log_root, log_series, cell)
        export_path = Path(log_dir) / "export.json"
        if not export_path.exists():
            missing.append(log_dir)
            continue
        if log_series != series["series"]:
            own_export = (
                Path(cell_log_dir(log_root, series["series"], cell)) / "export.json"
            )
            if own_export.exists():
                warnings.warn(
                    f"twin-routed replicate {cell['replicate']} also has an "
                    f"own-tree export; the twin wins: {own_export}",
                    UserWarning,
                    stacklevel=2,
                )
        sources.append(str(export_path))
        if key in colliding:
            # Design-shared key: never enters the analysis dict.
            if key not in excluded:
                excluded.append(key)
            continue
        with open(export_path, encoding="utf-8") as handle:
            cells[key] = json.load(handle)["samples"]
    return cells, sources, missing, excluded


def _cell_key(cell: dict[str, Any]) -> CellKey:
    """Analysis key for one matrix cell (train language outside the key)."""
    return (
        cell["benchmark"], cell["eval_language"], cell["condition"],
        cell["replicate"], cell["eval_variant"],
    )


def language_tier(series: dict[str, Any], language: str) -> int:
    """Bought tier of one language (0 unless the series tiers block says more)."""
    tiers = (series.get("tiers", {}) or {}).get("languages", {}) or {}
    return int(tiers.get(language, 0))


def cleared_at_tier(series: dict[str, Any], tier: int) -> list[str]:
    """Floor-cleared languages bought at or below one tier (series order)."""
    cleared = list((series.get("analysis", {}) or {}).get("floor_cleared", []))
    return [lang for lang in cleared if language_tier(series, lang) <= tier]


def family_languages(
    series: dict[str, Any], tier: int = 0
) -> tuple[list[str], list[str]]:
    """Delta_en languages and Delta_id languages from the series design.

    The family covers the cleared languages bought at or below the report
    tier (a tier-T report never demands cells from unbought languages).
    Delta_en covers those except the anchor's own train language; Delta_id
    covers the ones the pivot condition evaluates (minus its excludes).
    """
    cleared = cleared_at_tier(series, tier)
    conditions = series.get("conditions", {}) or {}
    anchor_train = str((conditions.get("english_anchor", {}) or {}).get("train", "en"))
    pivot = conditions.get("indonesian_anchor", {}) or {}
    pivot_train = str(pivot.get("train", "id"))
    pivot_excludes = list(pivot.get("exclude_eval_languages", []))
    delta_en = [lang for lang in cleared if lang != anchor_train]
    delta_id = [
        lang for lang in cleared
        if lang not in ([anchor_train, pivot_train] + pivot_excludes)
    ]
    return delta_en, delta_id


def require_family_coverage(
    cells: dict[CellKey, list[dict[str, Any]]],
    benchmark: str,
    delta_en: list[str],
    delta_id: list[str],
    replicates: list[int],
) -> None:
    """Fail loudly when a family cell lacks any replicate (no partial verdicts)."""
    needed: dict[tuple[str, str], set[int]] = {}
    for language in delta_en:
        needed[(language, "native")] = set()
        needed[(language, "english_anchor")] = set()
    for language in delta_id:
        needed[(language, "indonesian_anchor")] = set()
    for (bench, lang, cond, replicate, variant), _samples in cells.items():
        if bench == benchmark and variant is None and (lang, cond) in needed:
            needed[(lang, cond)].add(replicate)
    gaps = {
        f"{lang}/{cond}": sorted(set(replicates) - have)
        for (lang, cond), have in needed.items()
        if set(replicates) - have
    }
    if gaps:
        raise ValueError(f"family cells missing replicates (rerun the sweep): {gaps}")


def cell_runs(
    cells: dict[CellKey, list[dict[str, Any]]],
    benchmark: str,
    eval_language: str,
    condition: str,
    eval_variant: str | None = None,
) -> tuple[list[list[float]], str]:
    """Per-replicate item values across replicates (ordered by replicate)."""
    runs: dict[int, list[dict[str, Any]]] = {}
    for (bench, lang, cond, replicate, variant), samples in cells.items():
        if (
            bench == benchmark and lang == eval_language
            and cond == condition and variant == eval_variant
        ):
            runs[replicate] = samples
    if not runs:
        raise ValueError(f"no cells for {benchmark}/{eval_language}/{condition}/{eval_variant}")
    scorer = base.primary_scorer(next(iter(runs.values())))
    ordered = [base.score_values(runs[rep], scorer) for rep in sorted(runs)]
    return ordered, scorer


def pooled_accuracy(runs: list[list[float]]) -> float:
    """Mean over every item of every run."""
    return statistics.fmean([value for run in runs for value in run])


def primary_contrasts(
    cells: dict[CellKey, list[dict[str, Any]]],
    benchmark: str,
    delta_en: list[str],
    delta_id: list[str],
    n_draws: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Delta_en / Delta_id contrasts (anchor/pivot minus native, in points)."""
    out = []
    for language in delta_en:
        native, _ = cell_runs(cells, benchmark, language, "native")
        anchor, _ = cell_runs(cells, benchmark, language, "english_anchor")
        boot = inf.two_level_bootstrap(
            anchor, native, n_draws=n_draws,
            seed=inf.contrast_seed(seed, f"{benchmark}:Delta_en({language})"))
        out.append({
            "benchmark": benchmark, "language": language, "kind": "Delta_en",
            "estimate": boot["estimate"] * 100,
            "lo95": boot["lo95"] * 100, "hi95": boot["hi95"] * 100,
            "lo90": boot["lo90"] * 100, "hi90": boot["hi90"] * 100,
            "p_difference": boot["p_two_sided"],
        })
    for language in delta_id:
        native, _ = cell_runs(cells, benchmark, language, "native")
        pivot, _ = cell_runs(cells, benchmark, language, "indonesian_anchor")
        boot = inf.two_level_bootstrap(
            pivot, native, n_draws=n_draws,
            seed=inf.contrast_seed(seed, f"{benchmark}:Delta_id({language})"))
        out.append({
            "benchmark": benchmark, "language": language, "kind": "Delta_id",
            "estimate": boot["estimate"] * 100,
            "lo95": boot["lo95"] * 100, "hi95": boot["hi95"] * 100,
            "lo90": boot["lo90"] * 100, "hi90": boot["hi90"] * 100,
            "p_difference": boot["p_two_sided"],
        })
    return out


def contrast_discordance(
    cells: dict[CellKey, list[dict[str, Any]]],
    benchmark: str,
    eval_language: str,
    left_condition: str,
    right_condition: str,
) -> tuple[float, int]:
    """Paired discordance between two cells on shared items (max over replicates)."""
    left_samples = _paired_samples(cells, benchmark, eval_language, left_condition)
    right_samples = _paired_samples(cells, benchmark, eval_language, right_condition)
    scorer = base.primary_scorer(left_samples[0])
    worst, n = 0.0, 0
    for left, right in zip(left_samples, right_samples, strict=True):
        values_left, values_right = base.paired_values(left, right, scorer)
        pair = base.discordance_pair(values_left, values_right, len(values_left))
        worst = max(worst, pair["discordance"])
        n = max(n, int(pair["n_shared"]))
    return worst, n


def _paired_samples(
    cells: dict[CellKey, list[dict[str, Any]]],
    benchmark: str,
    eval_language: str,
    condition: str,
) -> list[list[dict[str, Any]]]:
    """Sample lists per replicate, ordered by replicate."""
    runs: dict[int, list[dict[str, Any]]] = {}
    for (bench, lang, cond, replicate, variant), samples in cells.items():
        if (
            bench == benchmark and lang == eval_language
            and cond == condition and variant is None
        ):
            runs[replicate] = samples
    return [runs[rep] for rep in sorted(runs)]


def replicate_panel(
    cells: dict[CellKey, list[dict[str, Any]]],
    benchmark: str,
    languages: list[str],
    delta_en: list[str],
    delta_id: list[str],
) -> dict[str, Any]:
    """Pooled run sd over native cells with the 10.5 replicate rule.

    Discordance is the max paired between-cell discordance over the
    primary contrasts (conservative for the MDE).
    """
    groups = []
    for language in languages:
        runs, _ = cell_runs(cells, benchmark, language, "native")
        groups.append([pooled_accuracy([run]) * 100 for run in runs])
    s_r, df = inf.pooled_run_sd(groups)
    lo, hi = inf.sd_interval(s_r, df)
    worst_q, n = 0.0, 0
    for language in delta_en:
        q, shared = contrast_discordance(cells, benchmark, language, "native", "english_anchor")
        worst_q, n = max(worst_q, q), max(n, shared)
    for language in delta_id:
        q, shared = contrast_discordance(cells, benchmark, language, "native", "indonesian_anchor")
        worst_q, n = max(worst_q, q), max(n, shared)
    if n == 0:
        raise ValueError("no shared items for discordance; cannot set the replicate rule")
    rule = inf.replicate_rule(s_r, lo, hi, worst_q, n)
    return {
        "s_r": round(s_r, 3), "df": df,
        "s_r_lo": round(lo, 3), "s_r_hi": round(hi, 3),
        "q": round(worst_q, 3), "n": n,
        "k": rule["k"], "paused": rule["paused"], "reason": rule["reason"],
    }


def merge_tier_cells(
    lower: dict[CellKey, list[dict[str, Any]]],
    upper: dict[CellKey, list[dict[str, Any]]],
) -> tuple[dict[CellKey, list[dict[str, Any]]], list[CellKey]]:
    """Union two tier loads; cross-tier duplicate keys join excluded.

    Mirrors the loader: a key shared across tiers (only the regression
    family can do this) stays out of the analysis dict so consumers fail
    loud instead of reading one tier silently.
    """
    dupes = sorted(set(lower) & set(upper), key=repr)
    merged = {**lower, **upper}
    for key in dupes:
        del merged[key]
    return merged, dupes


def main(argv: list[str] | None = None) -> dict[str, Any]:
    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env", override=False)
    parser = argparse.ArgumentParser(description="Assemble a tier matrix report.")
    parser.add_argument("--log-root", default="logs")
    parser.add_argument("--series", default="s01b_language_medium")
    parser.add_argument("--benchmark", default="gsm8k")
    parser.add_argument("--base-role", default="primary")
    parser.add_argument("--tier", type=int, default=0)
    parser.add_argument("--parked-trains", default="")
    parser.add_argument("--output-dir", default="results/tier0")
    parser.add_argument("--twin-series", default=None)
    parser.add_argument("--twin-replicates", default="")
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=47)
    args = parser.parse_args(argv)
    if args.tier not in (0, 2):
        raise ValueError("--tier takes 0 or 2 (tier 1 has its own driver)")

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
    parked = [piece.strip() for piece in args.parked_trains.split(",") if piece.strip()]
    if args.tier == 0 and parked:
        raise ValueError(
            "--parked-trains needs --tier 2; the tier-0 family is preregistered")
    cleared = cleared_at_tier(series, args.tier)
    if unknown := [lang for lang in parked if lang not in cleared]:
        raise ValueError(f"--parked-trains {unknown} outside cleared {cleared}")
    anchor_train = str(series["conditions"]["english_anchor"]["train"])
    pivot_train = str(series["conditions"]["indonesian_anchor"]["train"])
    if broken := [lang for lang in parked if lang in (anchor_train, pivot_train)]:
        raise ValueError(
            f"--parked-trains {broken} would break the anchor/pivot arms; "
            "park native trains only")
    cells0, sources0, missing0, excluded0 = load_tier_exports(
        args.log_root, args.series, 0, args.benchmark, args.base_role,
        twin_series=args.twin_series, twin_replicates=twin_reps,
    )
    if args.tier == 2:
        cells2, sources2, missing2, excluded2 = load_tier_exports(
            args.log_root, args.series, 2, args.benchmark, args.base_role)
        cells, dupes = merge_tier_cells(cells0, cells2)
        sources, missing = sources0 + sources2, missing0 + missing2
        excluded = list(dict.fromkeys(excluded0 + excluded2 + dupes))
    else:
        cells, sources, missing, excluded = cells0, sources0, missing0, excluded0
    if args.twin_series and missing0:
        preview = ", ".join(missing0[:5]) + (" ..." if len(missing0) > 5 else "")
        raise ValueError(
            f"twin mode needs every tier cell present "
            f"({len(missing0)} missing): {preview}")
    if missing:
        print(f"warning: {len(missing)} tier cells missing export.json:")
        for name in missing:
            print(f"  {name}")
    if not cells:
        raise ValueError("no tier cells found under the log root")
    delta_en, delta_id = family_languages(series, args.tier)
    delta_en = [lang for lang in delta_en if lang not in parked]
    delta_id = [lang for lang in delta_id if lang not in parked]
    if present := sorted({key[1] for key in cells if key[1] in parked}):
        print(f"warning: parked trains {present} have exports on disk; "
              "their verdicts are dropped from the family")
    # Provisional languages (pool_exclude per the series comment) count
    # toward family size and are flagged, per the 2026-12-02 amendment.
    pool_exclude = list(series.get("pool_exclude", []) or [])
    provisional = [lang for lang in dict.fromkeys([*delta_en, *delta_id])
                   if lang in pool_exclude]
    require_family_coverage(
        cells, args.benchmark, delta_en, delta_id, list(series["replicates"])
    )
    bound, _target = load_equivalence_bound(args.series)
    contrasts = primary_contrasts(
        cells, args.benchmark, delta_en, delta_id, args.draws, args.seed
    )
    family = summarize_primary_family(contrasts, bound)
    for row in family:  # display rounding only; verdicts used full precision
        row["estimate"] = round(row["estimate"], 2)
        row["lo95"] = round(row["lo95"], 2)
        row["hi95"] = round(row["hi95"], 2)
        row["p_holm"] = round(row["p_holm"], 4)
    panel = (
        replicate_panel(
            cells, args.benchmark,
            [anchor_train, *delta_en], delta_en, delta_id,
        )
        if args.tier == 0
        else None  # the k rule applied once, at tier 0
    )
    cell_rows = []
    for language in [anchor_train, *delta_en]:
        for condition in ("native", "english_anchor", "indonesian_anchor"):
            try:
                runs, _ = cell_runs(cells, args.benchmark, language, condition)
            except ValueError:
                continue
            flat = [value for run in runs for value in run]
            summary = base.cell_summary(flat, args.draws, args.seed)
            cell_rows.append({
                "language": language, "condition": condition,
                "replicates": len(runs), "n": int(summary["n"]),
                "accuracy": round(summary["accuracy"], 4),
                "lo95": round(summary["lo95"], 4), "hi95": round(summary["hi95"], 4),
                "wilson_lo": round(summary["wilson_lo"], 4),
                "wilson_hi": round(summary["wilson_hi"], 4),
            })
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    page = [
        f"# Tier-{args.tier} matrix report ({args.series} {args.benchmark}, {args.base_role} base)",
        "",
        f"benchmark {args.benchmark}; base {args.base_role}; backend sft; "
        f"replicates {list(series['replicates'])}; TOST bound {bound}; "
        f"draws {args.draws}; seed {args.seed}",
        "",
    ]
    if args.twin_series:
        r0_note = " (r0 base cells ride the twin tree)" if 0 in twin_reps else ""
        page += [
            f"pooled with {args.twin_series} twins for replicates {twin_reps}"
            f"{r0_note}; series membership per cell is in provenance.json",
            "",
        ]
    if parked:
        page += [
            f"parked trains excluded from the family: {parked}",
            "",
        ]
    if provisional:
        page += [
            f"provisional languages in the family (flagged per the "
            f"2026-12-02 amendment; count toward family size): {provisional}",
            "",
        ]
    page.append(rep.render_markdown_table(
        cell_rows,
        ["language", "condition", "replicates", "n", "accuracy",
         "lo95", "hi95", "wilson_lo", "wilson_hi"],
    ))
    page += ["", "## Primary family (Holm per benchmark)", ""]
    page.append(rep.render_markdown_table(
        family,
        ["benchmark", "language", "contrast", "estimate", "lo95", "hi95",
         "p_holm", "difference", "equivalence"],
    ))
    if panel is not None:
        page += ["", "## Replicate rule (pooled native cells)", ""]
        page.append(rep.render_markdown_table(
            [{
                "s_r": panel["s_r"], "df": panel["df"],
                "s_r_lo": panel["s_r_lo"], "s_r_hi": panel["s_r_hi"],
                "q": panel["q"], "n": panel["n"], "k": panel["k"],
                "paused": panel["paused"],
            }],
            ["s_r", "df", "s_r_lo", "s_r_hi", "q", "n", "k", "paused"],
        ))
        page += ["", panel["reason"], ""]
    else:
        page += [
            "",
            "k = 8 stands from the tier-0 replicate rule, which applied once.",
            "",
        ]
    report_name = f"tier{args.tier}.md"
    (out / report_name).write_text("\n".join(page), encoding="utf-8")
    rep.forest_plot(
        [f"{row['contrast']}({row['language']})" for row in family],
        [row["estimate"] for row in family],
        [row["lo95"] for row in family],
        [row["hi95"] for row in family],
        out / "contrasts.png",
        title=f"Tier-{args.tier} primary contrasts with 95% intervals (accuracy points)",
        equivalence_bound=bound,
    )
    provenance = base.provenance(sources)
    provenance["params"] = {
        "series": args.series, "benchmark": args.benchmark,
        "base_role": args.base_role, "tier": args.tier,
        "parked_trains": parked, "bound": bound,
        "provisional_in_family": provisional,
        "draws": args.draws, "seed": args.seed,
        "twin_series": args.twin_series, "twin_replicates": twin_reps,
        "excluded_shared_keys": [list(key) for key in excluded],
    }
    (out / "provenance.json").write_text(
        json.dumps(provenance, indent=2), encoding="utf-8")
    print(f"wrote {report_name}, contrasts.png, provenance.json to {out}")
    return {"cells": cell_rows, "family": family, "panel": panel}


if __name__ == "__main__":
    main()
