"""Assemble the tier-0 matrix report from sweep exports (S01b).

Reads one export.json per tier-0 gsm8k primary cell, computes the
pre-registered primary family (Delta_en for id/jv/su/min, Delta_id for
jv/su/min) with two-level bootstrap intervals, Holm adjustment and TOST
equivalence verdicts, the pooled run variance with the 10.5 replicate
rule, and writes tables, a forest plot and provenance. No hand numbers.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.evals.run_cells import cell_log_dir  # noqa: E402
from src.analysis import baseline as base  # noqa: E402
from src.analysis import inference as inf  # noqa: E402
from src.analysis import report as rep  # noqa: E402
from src.analysis.equivalence import tost_verdict  # noqa: E402
from src.utils.registry import expand_matrix, load_series  # noqa: E402

CellKey = tuple[str, str, str, int, str | None]  # benchmark, eval lang, condition, rep, variant


def load_tier_exports(
    log_root: str, series_name: str, tier: int = 0
) -> tuple[dict[CellKey, list[dict[str, Any]]], list[str]]:
    """Export samples per tier cell keyed (benchmark, lang, condition, rep, variant)."""
    series = load_series(series_name)
    cells: dict[CellKey, list[dict[str, Any]]] = {}
    sources: list[str] = []
    for cell in expand_matrix(series):
        if (
            cell["tier"] != tier
            or cell["benchmark"] != "gsm8k"
            or cell["base_role"] != "primary"
        ):
            continue
        key: CellKey = (
            cell["benchmark"], cell["eval_language"], cell["condition"],
            cell["replicate"], cell["eval_variant"],
        )
        if key in cells:
            continue
        export_path = Path(cell_log_dir(log_root, series["series"], cell)) / "export.json"
        if not export_path.exists():
            continue
        with open(export_path, encoding="utf-8") as handle:
            cells[key] = json.load(handle)["samples"]
        sources.append(str(export_path))
    return cells, sources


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
    languages: list[str],
    n_draws: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Delta_en / Delta_id contrasts with bootstrap intervals (points)."""
    out = []
    for language in languages:
        native, _ = cell_runs(cells, benchmark, language, "native")
        anchor, _ = cell_runs(cells, benchmark, language, "english_anchor")
        boot = inf.two_level_bootstrap(native, anchor, n_draws=n_draws, seed=seed)
        out.append({
            "label": f"Delta_en({language})",
            "estimate": boot["estimate"] * 100,
            "lo95": boot["lo95"] * 100, "hi95": boot["hi95"] * 100,
            "lo90": boot["lo90"] * 100, "hi90": boot["hi90"] * 100,
            "p": boot["p_two_sided"],
        })
        seed += 1
    for language in [lang for lang in languages if lang not in ("en", "id")]:
        native, _ = cell_runs(cells, benchmark, language, "native")
        pivot, _ = cell_runs(cells, benchmark, language, "indonesian_anchor")
        boot = inf.two_level_bootstrap(native, pivot, n_draws=n_draws, seed=seed)
        out.append({
            "label": f"Delta_id({language})",
            "estimate": boot["estimate"] * 100,
            "lo95": boot["lo95"] * 100, "hi95": boot["hi95"] * 100,
            "lo90": boot["lo90"] * 100, "hi90": boot["hi90"] * 100,
            "p": boot["p_two_sided"],
        })
        seed += 1
    return out


def adjudicate_family(
    contrasts: list[dict[str, Any]], bound: float
) -> list[dict[str, Any]]:
    """Holm-adjusted p-values plus TOST verdicts for the primary family."""
    adjusted = inf.holm_adjusted([contrast["p"] for contrast in contrasts])
    rows = []
    for contrast, p_holm in zip(contrasts, adjusted, strict=True):
        rows.append({
            "contrast": contrast["label"],
            "estimate": round(contrast["estimate"], 2),
            "lo95": round(contrast["lo95"], 2),
            "hi95": round(contrast["hi95"], 2),
            "p_holm": round(p_holm, 4),
            "verdict": tost_verdict(
                contrast["lo90"], contrast["hi90"],
                contrast["lo95"], contrast["hi95"], bound,
            ),
        })
    return rows


def replicate_panel(
    cells: dict[CellKey, list[dict[str, Any]]],
    benchmark: str,
    languages: list[str],
    seed: int,
) -> dict[str, Any]:
    """Pooled run sd over native cells with the 10.5 replicate rule."""
    groups = []
    for language in languages:
        runs, _ = cell_runs(cells, benchmark, language, "native")
        groups.append([pooled_accuracy([run]) * 100 for run in runs])
    s_r, df = inf.pooled_run_sd(groups)
    lo, hi = inf.sd_interval(s_r, df)
    # Discordance measured on the en native replicates (paired items).
    native_en, _ = cell_runs(cells, benchmark, "en", "native")
    pair_q = []
    for left_idx in range(len(native_en)):
        for right_idx in range(left_idx + 1, len(native_en)):
            left = native_en[left_idx]
            right = native_en[right_idx]
            pair_q.append(
                sum(1 for a, b in zip(left, right, strict=True) if a != b) / len(left)
            )
    q = statistics.fmean(pair_q) if pair_q else 0.2
    n = len(native_en[0]) if native_en and native_en[0] else 1319
    rule = inf.replicate_rule(s_r, lo, hi, q, n)
    return {
        "s_r": round(s_r, 3), "df": df,
        "s_r_lo": round(lo, 3), "s_r_hi": round(hi, 3),
        "q": round(q, 3), "n": n,
        "k": rule["k"], "paused": rule["paused"], "reason": rule["reason"],
        "seed": seed,
    }


def main(argv: list[str] | None = None) -> dict[str, Any]:
    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env", override=False)
    parser = argparse.ArgumentParser(description="Assemble the tier-0 matrix report.")
    parser.add_argument("--log-root", default="logs")
    parser.add_argument("--series", default="s01b_language_medium")
    parser.add_argument("--output-dir", default="results/tier0")
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=47)
    args = parser.parse_args(argv)

    series = load_series(args.series)
    cells, sources = load_tier_exports(args.log_root, args.series)
    floor_cleared = list((series.get("analysis", {}) or {}).get("floor_cleared", []))
    languages = [lang for lang in floor_cleared if lang != "en"]
    if not languages:
        raise ValueError("series pins no non-English floor_cleared languages")
    analysis = series.get("analysis", {}) or {}
    bound = float(analysis.get("equivalence_bound_points", 3.0))
    contrasts = primary_contrasts(cells, "gsm8k", languages, args.draws, args.seed)
    family = adjudicate_family(contrasts, bound)
    panel = replicate_panel(cells, "gsm8k", ["en", *languages], args.seed)

    cell_rows = []
    for language in ["en", *languages]:
        for condition in ("native", "english_anchor", "indonesian_anchor"):
            try:
                runs, _ = cell_runs(cells, "gsm8k", language, condition)
            except ValueError:
                continue
            acc = pooled_accuracy(runs)
            flat = [value for run in runs for value in run]
            lo_w, hi_w = inf.wilson_interval(round(sum(flat)), len(flat))
            cell_rows.append({
                "language": language, "condition": condition,
                "replicates": len(runs), "n": len(flat),
                "accuracy": round(acc, 4),
                "wilson_lo": round(lo_w, 4), "wilson_hi": round(hi_w, 4),
            })
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    page = ["# Tier-0 matrix report (S01b gsm8k, primary base)", ""]
    page.append(rep.render_markdown_table(
        cell_rows,
        ["language", "condition", "replicates", "n", "accuracy", "wilson_lo", "wilson_hi"],
    ))
    page += ["", f"## Primary family (Holm per benchmark, TOST bound {bound:.1f})", ""]
    page.append(rep.render_markdown_table(
        family, ["contrast", "estimate", "lo95", "hi95", "p_holm", "verdict"],
    ))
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
    (out / "tier0.md").write_text("\n".join(page), encoding="utf-8")
    rep.forest_plot(
        [row["contrast"] for row in family],
        [row["estimate"] for row in family],
        [row["lo95"] for row in family],
        [row["hi95"] for row in family],
        out / "contrasts.png",
        title="Tier-0 primary contrasts with 95% intervals (accuracy points)",
        equivalence_bound=bound,
    )
    (out / "provenance.json").write_text(
        json.dumps(base.provenance(sources), indent=2), encoding="utf-8")
    print(f"wrote tier0.md, contrasts.png, provenance.json to {out}")
    return {"cells": cell_rows, "family": family, "panel": panel}


if __name__ == "__main__":
    main()
