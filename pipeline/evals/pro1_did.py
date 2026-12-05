"""Contamination difference-in-differences on the base_pro1 sweep.

Joins base and base_pro1 per-item scores on the solved pro1 items per
language pair and runs contamination_did (methodology 5.5, 10.4):
[A(en) - A^pro1(en)] - [A(L) - A^pro1(L)] with two-level bootstrap
intervals. Writes did.md plus a forest plot into results/pro1/.

  uv run python -m pipeline.evals.pro1_did
"""

from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.evals.run_cells import newest_log  # noqa: E402
from src.analysis.inference import bh_adjusted, contamination_did, wilson_interval  # noqa: E402
from src.analysis.logs import tidy_log, to_correct  # noqa: E402
from src.analysis.report import forest_plot, render_markdown_table  # noqa: E402

LANGS = ["id", "jv", "su", "min", "ace", "ban", "bjn", "bug"]
SCORER = "numeric_match_locale"
FLOOR_INTERVAL = "(methodology 10.5)"


def cell_scores(log_dir: str, scorer: str = SCORER) -> dict[str, float]:
    """Per-item 0/1 scores keyed by sample id from a cell's fullest log."""
    rows = tidy_log(newest_log(log_dir))
    out = {}
    for row in rows:
        value = to_correct(row["correct"].get(scorer))
        if value is not None:
            out[row["item"]] = value
    return out


def solved_ids(pro1_rows: list[dict]) -> set[str]:
    """Ids flagged pro1_solved in pro1 test rows."""
    return {str(row["id"]) for row in pro1_rows if row.get("pro1_solved")}


def restrict(scores: dict[str, float], keep: set[str]) -> list[float]:
    """Scores in sorted-id order over the kept subset (paired alignment)."""
    return [scores[item] for item in sorted(keep) if item in scores]


def did_inputs(
    log_root: str, series: str, lang: str, solved: dict[str, set[str]]
) -> tuple[dict[str, list[float]], int]:
    """Paired per-item lists for one language pair on solved items.

    Uses the intersection of the English and L solved sets so both drops
    difference over identical items.
    """
    keep = solved["en"] & solved[lang]
    base = f"{log_root}/{series}/gsm8k"
    cells = {
        "en": cell_scores(f"{base}/en/base/primary-r0"),
        "en_pro1": cell_scores(f"{base}/en/base_pro1-pro1/primary-r0"),
        "lang": cell_scores(f"{base}/{lang}/base/primary-r0"),
        "lang_pro1": cell_scores(f"{base}/{lang}/base_pro1-pro1/primary-r0"),
    }
    return {key: restrict(scores, keep) for key, scores in cells.items()}, len(keep)


def smoke_consistent(log_dir: str, scorer: str = SCORER) -> tuple[bool, str]:
    """Full-cell accuracy inside its own smoke's Wilson interval."""
    logs = sorted(glob.glob(f"{log_dir}/*.eval"))
    if len(logs) < 2:
        return True, "single log"
    full = tidy_log(newest_log(log_dir))
    rest = [path for path in logs if path != newest_log(log_dir)]
    smoke = tidy_log(sorted(rest)[-1])
    full_acc = sum(to_correct(r["correct"].get(scorer)) or 0 for r in full) / len(full)
    hits = sum(1 for r in smoke if to_correct(r["correct"].get(scorer)))
    low, high = wilson_interval(hits, len(smoke))
    return low <= full_acc <= high, f"full {full_acc:.3f} vs smoke [{low:.3f},{high:.3f}]"


def main(argv: list[str] | None = None) -> dict:
    """Compute every language-pair DiD plus validity checks."""
    parser = argparse.ArgumentParser(description="Contamination DiD on base_pro1.")
    parser.add_argument("--log-root", default="logs")
    parser.add_argument("--series", default="s01_language_medium")
    parser.add_argument("--output-dir", default="results/pro1")
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=47)
    args = parser.parse_args(argv)

    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env", override=False)
    from datasets import load_dataset

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    template = "sanggusti/gsm8k-{language}-pro1"
    solved = {
        lang: solved_ids([dict(r) for r in load_dataset(
            template.format(language=lang), split="test")])
        for lang in ["en", *LANGS]
    }
    rows, labels, estimates, lowers, uppers, p_values = [], [], [], [], [], []
    checks: dict[str, tuple[bool, str]] = {}
    for lang in LANGS:
        cells, n = did_inputs(args.log_root, args.series, lang, solved)
        assert all(len(v) == n for v in cells.values()), f"pairing gap in {lang}"
        means = {key: sum(v) / n for key, v in cells.items()}
        drop_en = means["en"] - means["en_pro1"]
        drop_lang = means["lang"] - means["lang_pro1"]
        did = contamination_did(
            [cells["en"]], [cells["en_pro1"]], [cells["lang"]], [cells["lang_pro1"]],
            n_draws=args.draws, seed=args.seed,
        )
        rows.append({
            "language": lang, "n": n,
            "A(en)": f"{means['en']:.3f}", "A^pro1(en)": f"{means['en_pro1']:.3f}",
            "drop_en": f"{drop_en * 100:+.1f}",
            "A(L)": f"{means['lang']:.3f}", "A^pro1(L)": f"{means['lang_pro1']:.3f}",
            "drop_L": f"{drop_lang * 100:+.1f}",
            "DiD": f"{did['estimate'] * 100:+.1f}",
            "95% CI": f"[{did['lo95'] * 100:+.1f},{did['hi95'] * 100:+.1f}]",
            "p": did["p_two_sided"],
        })
        labels.append(lang)
        estimates.append(did["estimate"] * 100)
        lowers.append(did["lo95"] * 100)
        uppers.append(did["hi95"] * 100)
        p_values.append(did["p_two_sided"])
        for cell in ("en", lang):
            if cell not in checks:
                log_dir = f"{args.log_root}/{args.series}/gsm8k/{cell}/base_pro1-pro1/primary-r0"
                ok, detail = smoke_consistent(log_dir)
                checks[cell] = (ok, detail)
    for row, p_bh in zip(rows, bh_adjusted(p_values), strict=True):
        row["p"] = f"{row['p']:.4f}"
        row["p_BH"] = f"{p_bh:.4f}"
    lines = [
        "# Contamination difference-in-differences (base models)",
        "",
        "Per language pair on solved pro1 items (pairwise intersection):",
        "",
        render_markdown_table(rows, ["language", "n", "A(en)", "A^pro1(en)", "drop_en",
                                            "A(L)", "A^pro1(L)", "drop_L", "DiD", "95% CI",
                                            "p", "p_BH"]),
        "",
        "Drops and DiD in accuracy points. Intervals are two-level bootstrap",
        f"95% ({args.draws} draws, seed {args.seed}) {FLOOR_INTERVAL}.",
        "p_BH is the Benjamini-Hochberg value over the 8 pairs (exploratory).",
        "Common-mode shifts (magnitude inflation, absurdity, digit fragility)",
        "difference out of the DiD to first order; MGSM-Pro finds low-resource",
        "languages more digit-fragile, which would bias the DiD downward as a",
        "contamination bound.",
        "",
        "Smoke consistency (full cell inside its own 20-item smoke interval):",
        "",
    ]
    lines += [f"- {cell}/base_pro1: {'PASS' if ok else 'FAIL'} ({detail})"
              for cell, (ok, detail) in sorted(checks.items())]
    lines += [""]
    (out_dir / "did.md").write_text("\n".join(lines), encoding="utf-8")
    forest_plot(labels, estimates, lowers, uppers, out_dir / "did.png",
                title="Contamination DiD by language (points, 95% interval)")
    print("\n".join(lines))
    return {"rows": rows, "checks": checks}


if __name__ == "__main__":
    main()
