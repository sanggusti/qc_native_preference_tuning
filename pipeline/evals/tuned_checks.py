"""Tuned-checkpoint English regression and pro1-drop checks (T8).

Zero-GPU analysis of existing logs. Per tuned language L (id/jv/su/min
via s01b twins for r1-r3, bjn/ban local r1-r8):

- Reg(L): English accuracy of the L-tuned checkpoint minus the
  English-native finetune (methodology E4), two-level bootstrap.
- Reg_B(L): same minus the untuned base (single s01b r0 run; the
  run-level base uncertainty honestly collapses).
- Tuned-vs-base pro1 drop: [A_t(L) - A_t^pro1(L)] - [A_b(L) - A_b^pro1(L)]
  on the en/L solved intersection via contamination_did: positive means
  tuning memorized train numbers. The full symmetric tuned DiD needs
  tuned-on-en-pro1 cells (never run); this is the computable half.

All three are exploratory BH-6 families. Writes tuned_checks.md plus a
forest plot into results/tuned_checks/.

  uv run python -m pipeline.evals.tuned_checks
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.evals.pro1_did import (  # noqa: E402
    SCORER,
    cell_scores,
    restrict,
    smoke_consistent,
    solved_ids,
)
from pipeline.evals.tier_report import (  # noqa: E402
    check_twin_design,
    resolve_log_series,
)
from src.analysis import inference as inf  # noqa: E402
from src.analysis.report import forest_plot, render_markdown_table  # noqa: E402

LANGS = ["id", "jv", "su", "min", "bjn", "ban"]
TIER0_LANGS = ["id", "jv", "su", "min"]
TWIN_LANGS = ["en", "id", "jv", "su", "min"]
PRO1_TEMPLATE = "sanggusti/gsm8k-{language}-pro1"


def rep_series(
    series: str,
    twin_series: str | None,
    twin_reps: list[int],
    train_lang: str,
    replicate: int,
) -> str:
    """Log-tree series for one replicate (only twin languages ride s01b)."""
    if train_lang not in TWIN_LANGS:
        return series
    return resolve_log_series(series, twin_series, twin_reps, replicate)


def lang_reps(
    lang: str, twin_reps: list[int], n_local: int = 8
) -> list[int]:
    """Replicate ids with tuned cells (tier-0 languages pool twin r1-r3)."""
    if lang in TIER0_LANGS:
        return sorted(set(twin_reps) | set(range(4, n_local + 1)))
    return list(range(1, n_local + 1))


def cond_runs(
    log_root: str,
    series: str,
    twin_series: str | None,
    twin_reps: list[int],
    eval_lang: str,
    cond_dir: str,
    reps: list[int],
    keep: set[str] | None = None,
    role: str = "primary",
    train_lang: str | None = None,
) -> list[list[float]]:
    """Per-replicate item vectors for one cell (sorted-id alignment)."""
    runs = []
    for rep in reps:
        log_series = rep_series(
            series, twin_series, twin_reps, train_lang or eval_lang, rep)
        scores = cell_scores(
            f"{log_root}/{log_series}/gsm8k/{eval_lang}/{cond_dir}/{role}-r{rep}"
        )
        runs.append(restrict(scores, keep) if keep is not None else
                    [scores[item] for item in sorted(scores)])
    return runs


def reg_row(
    lang: str,
    reg_runs: list[list[float]],
    ref_runs: list[list[float]],
    ref_name: str,
    n_draws: int,
    seed: int,
) -> dict[str, Any]:
    """One English-regression contrast in points (tuned minus reference)."""
    boot = inf.two_level_bootstrap(
        reg_runs, ref_runs, n_draws=n_draws,
        seed=inf.contrast_seed(seed, f"Reg-{ref_name}({lang})"),
    )
    return {
        "label": f"Reg-{ref_name}({lang})",
        "language": lang,
        "estimate": boot["estimate"] * 100,
        "lo95": boot["lo95"] * 100,
        "hi95": boot["hi95"] * 100,
        "p": boot["p_two_sided"],
    }


def drop_did_row(
    lang: str,
    tuned: list[list[float]],
    tuned_pro1: list[list[float]],
    base: list[list[float]],
    base_pro1: list[list[float]],
    n: int,
    n_draws: int,
    seed: int,
) -> dict[str, Any]:
    """Tuned-vs-base pro1 drop in points (positive = tuning memorized)."""
    did = inf.contamination_did(
        tuned, tuned_pro1, base, base_pro1,
        n_draws=n_draws, seed=inf.contrast_seed(seed, f"drop-DiD({lang})"),
    )
    def flat(runs: list[list[float]]) -> list[float]:
        return [v for run in runs for v in run]

    tuned_drop = (sum(flat(tuned)) - sum(flat(tuned_pro1))) / len(flat(tuned))
    base_drop = (sum(flat(base)) - sum(flat(base_pro1))) / len(flat(base))
    return {
        "label": f"drop-DiD({lang})",
        "language": lang,
        "n": n,
        "tuned_drop": tuned_drop * 100,
        "base_drop": base_drop * 100,
        "estimate": did["estimate"] * 100,
        "lo95": did["lo95"] * 100,
        "hi95": did["hi95"] * 100,
        "p": did["p_two_sided"],
    }


def with_bh(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Attach BH-adjusted p-values over the row family (exploratory)."""
    adjusted = inf.bh_adjusted([row["p"] for row in rows])
    return [{**row, "p_bh": value} for row, value in zip(rows, adjusted, strict=True)]


def main(argv: list[str] | None = None) -> dict[str, Any]:
    """Compute Reg/Reg_B/drop-DiD rows plus validity checks."""
    parser = argparse.ArgumentParser(description="Tuned-checkpoint E4/pro1 checks.")
    parser.add_argument("--log-root", default="logs")
    parser.add_argument("--series", default="s01c_language_medium")
    parser.add_argument("--twin-series", default="s01b_language_medium")
    parser.add_argument("--twin-replicates", default="1,2,3")
    parser.add_argument("--output-dir", default="results/tuned_checks")
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=47)
    args = parser.parse_args(argv)

    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env", override=False)
    from datasets import load_dataset

    from src.utils.registry import load_series

    twin_reps = [int(rep) for rep in args.twin_replicates.split(",") if rep]
    check_twin_design(load_series(args.series), args.twin_series, twin_reps)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    solved = {
        lang: solved_ids([dict(r) for r in load_dataset(
            PRO1_TEMPLATE.format(language=lang), split="test")])
        for lang in ["en", *LANGS]
    }
    base_en = cond_runs(
        args.log_root, args.twin_series, None, [],
        "en", "base", [0], role="primary",
    )
    en_native = cond_runs(
        args.log_root, args.series, args.twin_series, twin_reps,
        "en", "native", lang_reps("id", twin_reps),
    )
    reg_rows, reg_b_rows, did_rows, checks = [], [], [], {}
    log_paths = []
    for lang in LANGS:
        reps = lang_reps(lang, twin_reps)
        keep = solved["en"] & solved[lang]
        reg = cond_runs(
            args.log_root, args.series, args.twin_series, twin_reps,
            "en", f"regression-{lang}", reps, train_lang=lang,
        )
        reg_rows.append(reg_row(lang, reg, en_native, "sft", args.draws, args.seed))
        reg_b_rows.append(reg_row(lang, reg, base_en, "base", args.draws, args.seed))
        tuned = cond_runs(
            args.log_root, args.series, args.twin_series, twin_reps,
            lang, "native", reps, keep,
        )
        tuned_pro1 = cond_runs(
            args.log_root, args.series, args.twin_series, twin_reps,
            lang, "native_pro1-pro1", reps, keep,
        )
        base_series = (args.twin_series if lang in TIER0_LANGS
                       else args.series)
        base = cond_runs(
            args.log_root, base_series, None, [],
            lang, "base", [0], keep,
        )
        base_pro1 = cond_runs(
            args.log_root, base_series, None, [],
            lang, "base_pro1-pro1", [0], keep,
        )
        assert all(len(run) == len(keep) for run in tuned + tuned_pro1), (
            f"pairing gap in tuned {lang}")
        assert all(len(run) == len(keep) for run in base + base_pro1), (
            f"pairing gap in base {lang}")
        did_rows.append(drop_did_row(
            lang, tuned, tuned_pro1, base, base_pro1, len(keep),
            args.draws, args.seed,
        ))
        log_paths += [
            f"{args.log_root}/{args.series}/gsm8k/en/regression-{lang}",
            f"{args.log_root}/{args.series}/gsm8k/{lang}/native_pro1-pro1",
        ]
        if lang not in checks:
            # r8 cell is local for every language (twins are r1-r3)
            log_dir = (f"{args.log_root}/{args.series}/gsm8k/{lang}"
                       f"/native_pro1-pro1/primary-r{reps[-1]}")
            checks[lang] = smoke_consistent(log_dir)

    reg_rows, reg_b_rows, did_rows = (
        with_bh(reg_rows), with_bh(reg_b_rows), with_bh(did_rows))
    lines = [
        "# Tuned-checkpoint English regression and pro1-drop checks",
        "",
        f"series {args.series} (+ {args.twin_series} r{twin_reps} twins); "
        f"draws {args.draws}; seed {args.seed} (per-contrast label-stable).",
        "",
        "Reg(L): English accuracy of the L-tuned checkpoint minus the "
        "English-native finetune (E4). Reg_B(L): minus the untuned base "
        "(single s01b r0 run). drop-DiD: tuned minus base in-language "
        "pro1 drop, positive = tuning memorized train numbers. Points; "
        "exploratory BH-6 per family. All base legs are Qwen (s01b/s01c); "
        "results/pro1/did.md used a Gemma s01 base, so its drops are not "
        "comparable row-for-row.",
        "",
        "## English regression (Reg and Reg_B)",
        "",
        render_markdown_table(
            [{"language": row["language"],
              "Reg": f"{row['estimate']:+.2f}",
              "95% CI": f"[{row['lo95']:+.2f},{row['hi95']:+.2f}]",
              "p": f"{row['p']:.4f}", "p_bh": f"{row['p_bh']:.4f}",
              "Reg_B": f"{row_b['estimate']:+.2f}",
              "95% CI_B": f"[{row_b['lo95']:+.2f},{row_b['hi95']:+.2f}]",
              "p_B": f"{row_b['p']:.4f}", "p_bh_B": f"{row_b['p_bh']:.4f}"}
             for row, row_b in zip(reg_rows, reg_b_rows, strict=True)],
            ["language", "Reg", "95% CI", "p", "p_bh", "Reg_B", "95% CI_B",
             "p_B", "p_bh_B"],
        ),
        "",
        "## Tuned-vs-base pro1 drop",
        "",
        render_markdown_table(
            [{"language": row["language"], "n": row["n"],
              "tuned drop": f"{row['tuned_drop']:+.1f}",
              "base drop": f"{row['base_drop']:+.1f}",
              "DiD": f"{row['estimate']:+.1f}",
              "95% CI": f"[{row['lo95']:+.1f},{row['hi95']:+.1f}]",
              "p": f"{row['p']:.4f}", "p_bh": f"{row['p_bh']:.4f}"}
             for row in did_rows],
            ["language", "n", "tuned drop", "base drop", "DiD", "95% CI",
             "p", "p_bh"],
        ),
        "",
        "Smoke consistency (full native_pro1 cell inside its own smoke interval):",
        "",
        *[f"- {lang}: {'PASS' if ok else 'FAIL'} ({detail})"
          for lang, (ok, detail) in checks.items()],
    ]
    (out_dir / "tuned_checks.md").write_text("\n".join(lines) + "\n")
    forest_plot(
        [row["label"] for row in reg_rows],
        [row["estimate"] for row in reg_rows],
        [row["lo95"] for row in reg_rows],
        [row["hi95"] for row in reg_rows],
        out_dir / "contrasts.png",
        title="English regression by tuned language (points, 95% interval)",
    )
    import json

    provenance = {
        "params": {"series": args.series, "twin_series": args.twin_series,
                   "twin_replicates": twin_reps, "draws": args.draws,
                   "seed": args.seed, "scorer": SCORER},
        "logs": sorted(set(log_paths)),
    }
    (out_dir / "provenance.json").write_text(json.dumps(provenance, indent=1))
    return {"rows": len(reg_rows) + len(reg_b_rows) + len(did_rows)}


if __name__ == "__main__":
    main()
