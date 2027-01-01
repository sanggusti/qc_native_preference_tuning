"""Medpool M1 format-gate report (T10/F15 source).

Zero-GPU analysis of existing logs. Reads the medpool-en untuned base
cell plus the four M1 training-format groups (S01m bare-target r1/r2,
choices-aware RFT-SFT r1/r2, the letter-only control, 12B-teacher
distillation) and reports choice accuracy with Wilson 95% intervals,
paired discordance vs base with McNemar exact p, and the criterion-1
verdict (accuracy >= 0.626 = base 0.576 + 0.05 MDE; criterion 1 in
docs/benchmarks.md section 4, derivation in docs/recipe_report.md
section 3).

Train rows and losses are ledger constants (docs/experiments.md
section 3), not log-derived; everything else is computed here.

  uv run python -m pipeline.evals.medpool_m1_report
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.evals.pro1_did import cell_scores  # noqa: E402
from pipeline.evals.run_cells import newest_log  # noqa: E402
from src.analysis import baseline as base  # noqa: E402
from src.analysis.inference import mcnemar_exact, wilson_interval  # noqa: E402
from src.analysis.report import render_markdown_table  # noqa: E402

SCORER = "choice"
# Criterion-1 bar: base 0.576 + 0.05 MDE (docs/recipe_report.md section 3).
BAR = 0.626
N_ITEMS = 250  # medpool test split size

# (reader label, cell log dir, train rows, train loss or None when unlogged)
VARIANTS: list[tuple[str, str, int, float | None]] = [
    ("base (untuned Qwen 3.5 2B)", "logs/s01m_language_medium/medpool/en/base/primary-r0", 0, None),
    ("bare-target SFT r1", "logs/s01m_language_medium/medpool/en/native/primary-r1", 1000, 0.81),
    ("bare-target SFT r2", "logs/s01m_language_medium/medpool/en/native/primary-r2", 1000, 0.82),
    ("RFT-SFT r1", "logs/s01c_language_medium/medpool/en/native/primary-r1", 770, 0.45),
    ("RFT-SFT r2", "logs/s01c_language_medium/medpool/en/native/primary-r2", 770, 0.455),
    ("letter-only control", "logs/dev/medpool-en-letter-r1", 1000, 0.87),
    ("12B-teacher distillation", "logs/dev/medpool-en-teacher-r1", 894, 0.607),
]


def discordance(
    variant: dict[str, float], base_scores: dict[str, float]
) -> tuple[int, int]:
    """(fixed, broken) item counts of variant vs base on shared ids."""
    shared = sorted(set(variant) & set(base_scores))
    fixed = sum(1 for i in shared if variant[i] > base_scores[i])
    broken = sum(1 for i in shared if variant[i] < base_scores[i])
    return fixed, broken


def ladder_row(
    label: str,
    log_dir: str,
    train_rows: int,
    train_loss: float | None,
    base_scores: dict[str, float],
    gated: bool = True,
) -> dict[str, Any]:
    """One gate row: accuracy, Wilson interval, discordance, verdict."""
    scores = cell_scores(log_dir, scorer=SCORER)
    n = len(scores)
    assert n == N_ITEMS, f"{log_dir}: {n} items, expected {N_ITEMS}"
    hits = int(sum(scores.values()))
    acc = hits / n
    lo, hi = wilson_interval(hits, n)
    fixed, broken = discordance(scores, base_scores)
    return {
        "variant": label,
        "train_rows": train_rows,
        "train_loss": train_loss,
        "n": n,
        "hits": hits,
        "accuracy": acc,
        "wilson_lo": lo,
        "wilson_hi": hi,
        "fixed": fixed,
        "broken": broken,
        "mcnemar_p": mcnemar_exact(broken, fixed),
        "verdict": ("PASS" if acc >= BAR else "FAIL") if gated else "ref",
    }


def main(argv: list[str] | None = None) -> dict[str, Any]:
    """Write results/medpool_m1/medpool_m1.md plus provenance.json."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="results/medpool_m1")
    args = parser.parse_args(argv)
    out = PROJECT_ROOT / args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    base_scores = cell_scores(VARIANTS[0][1], scorer=SCORER)
    rows = [
        ladder_row(label, log_dir, train_rows, loss, base_scores,
                   gated=i > 0)
        for i, (label, log_dir, train_rows, loss) in enumerate(VARIANTS)
    ]
    table = [
        {
            "Variant": r["variant"],
            "Train rows": str(r["train_rows"]),
            "Train loss": f"{r['train_loss']:.3f}" if r["train_loss"] is not None else "-",
            "n": str(r["n"]),
            "Hits": str(r["hits"]),
            "Accuracy": f"{r['accuracy']:.3f}",
            "Wilson 95%": f"[{r['wilson_lo']:.3f},{r['wilson_hi']:.3f}]",
            "Fixed": str(r["fixed"]),
            "Broken": str(r["broken"]),
            "McNemar p": f"{r['mcnemar_p']:.2g}",
            "Gate": r["verdict"],
        }
        for r in rows
    ]
    body = (
        "# Medpool M1 format gate: no training format clears the bar\n\n"
        "Medpool-en choice accuracy (4 options, chance 0.25) for the untuned "
        "base and the four M1 training-format groups, all on Qwen 3.5 2B "
        "with the pinned LoRA recipe. Fixed/Broken count items the variant "
        "flips vs base (McNemar exact); the gate is criterion-1 accuracy >= "
        f"{BAR} (base 0.576 + 0.05 MDE; criterion 1 in docs/benchmarks.md "
        "section 4, derivation in docs/recipe_report.md section 3); the "
        "base row is the ungated reference (ref). Train rows and losses are "
        "ledger constants (docs/experiments.md section 3).\n\n"
        + render_markdown_table(
            table,
            ["Variant", "Train rows", "Train loss", "n", "Hits",
             "Accuracy", "Wilson 95%", "Fixed", "Broken", "McNemar p",
             "Gate"])
        + "\n\nSOURCES: eval logs under logs/s01m_language_medium/medpool/en, "
          "logs/s01c_language_medium/medpool/en, logs/dev/medpool-en-letter-r1, "
          "logs/dev/medpool-en-teacher-r1 (fullest log per cell; SHAs in "
          "provenance.json).\n"
    )
    (out / "medpool_m1.md").write_text(body)
    log_files = [newest_log(VARIANTS[i][1]) for i in range(len(VARIANTS))]
    with open(out / "provenance.json", "w", encoding="utf-8") as handle:
        json.dump(base.provenance(log_files), handle, indent=2)
    return {"rows": rows, "output_dir": str(out)}


if __name__ == "__main__":
    main()
