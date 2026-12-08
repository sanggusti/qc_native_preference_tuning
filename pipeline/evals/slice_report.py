"""Assemble the vertical-slice report from four cell exports.

One tier-0 family (native, native_pro1, base, base_pro1 on en) through the
analysis driver: per-cell estimates with Wilson intervals, the native
effect with McNemar, the contamination DiD with a two-level bootstrap
interval, output covariates, one forest plot, and provenance. Follows the
pre-spec in results/vertical_slice/spec.md; accuracy values gate nothing.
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

from pipeline.evals.run_cells import cell_log_dir, newest_log  # noqa: E402
from src.analysis import baseline as base  # noqa: E402
from src.analysis import inference as inf  # noqa: E402
from src.analysis import report as rep  # noqa: E402
from src.utils.registry import expand_matrix, load_series  # noqa: E402

SLICE_CELLS = [
    # (condition, eval_variant, replicate)
    ("native", None, 1),
    ("native_pro1", "pro1", 1),
    ("base", None, 0),
    ("base_pro1", "pro1", 0),
]


def _load_json(path: Path) -> Any:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def load_slice_exports(
    log_root: str, series_name: str
) -> tuple[dict[tuple[str, str | None, int], list[dict[str, Any]]], list[str]]:
    """Export samples per slice cell keyed (condition, variant, replicate)."""
    series = load_series(series_name)
    cells: dict[tuple[str, str | None, int], list[dict[str, Any]]] = {}
    log_files: list[str] = []
    for cell in expand_matrix(series):
        key = (cell["condition"], cell["eval_variant"], cell["replicate"])
        if (
            key not in SLICE_CELLS
            or cell["benchmark"] != "gsm8k"
            or cell["eval_language"] != "en"
            or cell["base_role"] != "primary"
            or key in cells
        ):
            continue
        log_dir = cell_log_dir(log_root, series["series"], cell)
        export_path = Path(log_dir) / "export.json"
        if not export_path.exists():
            raise FileNotFoundError(f"slice cell missing export.json: {log_dir}")
        cells[key] = _load_json(export_path)["samples"]
        log_files.append(newest_log(log_dir))
    missing = [key for key in SLICE_CELLS if key not in cells]
    if missing:
        raise ValueError(f"slice cells not in matrix: {missing}")
    return cells, log_files


def cell_row(
    label: str, samples: list[dict[str, Any]], n_draws: int, seed: int
) -> dict[str, Any]:
    """One report row: accuracy, Wilson CI, output covariates."""
    scorer = base.primary_scorer(samples)
    summary = base.cell_summary(base.score_values(samples, scorer), n_draws, seed)
    words = [s.get("completion_words", 0) for s in samples]
    return {
        "cell": label,
        "n": int(summary["n"]),
        "accuracy": round(summary["accuracy"], 4),
        "wilson_lo": round(summary["wilson_lo"], 4),
        "wilson_hi": round(summary["wilson_hi"], 4),
        "mean_words": round(statistics.fmean(words), 1) if words else 0.0,
        "cap_hit_share": round(
            sum(1 for s in samples if s.get("cap_hit_approx")) / len(samples), 4
        ) if samples else 0.0,
        "fidelity": {
            label: round(share, 3)
            for label, share in base.fidelity_shares(samples).items()
        },
    }


def shared_scorer(*groups: list[dict[str, Any]]) -> str:
    """One scorer for a contrast; cells must agree or the pairing is void."""
    scorers = {base.primary_scorer(samples) for samples in groups}
    if len(scorers) != 1:
        raise ValueError(f"contrast cells disagree on scorer: {sorted(scorers)}")
    return scorers.pop()


def native_effect(
    native: list[dict[str, Any]], ref: list[dict[str, Any]], seed: int,
    n_draws: int = 10000,
) -> dict[str, Any]:
    """Native-minus-base in points with McNemar and bootstrap interval."""
    scorer = shared_scorer(native, ref)
    left, right = base.paired_values(native, ref, scorer)
    pair = base.discordance_pair(left, right, len(left), seed)
    boot = inf.two_level_bootstrap([left], [right], n_draws=n_draws, seed=seed)
    return {
        "label": "native minus base (en)",
        "estimate_points": round(boot["estimate"] * 100, 2),
        "lo95": round(boot["lo95"] * 100, 2),
        "hi95": round(boot["hi95"] * 100, 2),
        "mcnemar_p": pair["mcnemar_p"],
        "discordance": round(pair["discordance"], 4),
        "n_shared": int(pair["n_shared"]),
    }


def contamination_did_slice(
    native: list[dict[str, Any]],
    native_pro1: list[dict[str, Any]],
    ref: list[dict[str, Any]],
    ref_pro1: list[dict[str, Any]],
    seed: int,
    n_draws: int = 10000,
) -> dict[str, Any]:
    """Pro1 DiD in points (single replicate: item resampling only)."""
    scorer = shared_scorer(native, native_pro1, ref, ref_pro1)
    runs = [
        base.score_values(samples, scorer)
        for samples in (native, native_pro1, ref, ref_pro1)
    ]
    did = inf.contamination_did(
        [runs[0]], [runs[1]], [runs[2]], [runs[3]], n_draws=n_draws, seed=seed
    )
    return {
        "label": "contamination DiD (en)",
        "estimate_points": round(did["estimate"] * 100, 2),
        "lo95": round(did["lo95"] * 100, 2),
        "hi95": round(did["hi95"] * 100, 2),
        "p_two_sided": round(did["p_two_sided"], 4),
    }


def main(argv: list[str] | None = None) -> dict[str, Any]:
    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env", override=False)
    parser = argparse.ArgumentParser(description="Assemble the vertical-slice report.")
    parser.add_argument("--log-root", default="logs")
    parser.add_argument("--series", default="s01b_language_medium")
    parser.add_argument("--output-dir", default="results/vertical_slice")
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=47)
    args = parser.parse_args(argv)

    series = load_series(args.series)
    cells, log_files = load_slice_exports(args.log_root, args.series)
    labels = {
        ("native", None, 1): "native / en / r1",
        ("native_pro1", "pro1", 1): "native_pro1 / en / r1",
        ("base", None, 0): "base / en",
        ("base_pro1", "pro1", 0): "base_pro1 / en",
    }
    rows = [
        cell_row(labels[key], cells[key], args.draws, args.seed)
        for key in SLICE_CELLS
    ]
    effect = native_effect(
        cells[("native", None, 1)], cells[("base", None, 0)],
        args.seed, args.draws,
    )
    did = contamination_did_slice(
        cells[("native", None, 1)], cells[("native_pro1", "pro1", 1)],
        cells[("base", None, 0)], cells[("base_pro1", "pro1", 0)],
        args.seed + 1, args.draws,
    )
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    table_rows = [
        {key: row[key] for key in
         ("cell", "n", "accuracy", "wilson_lo", "wilson_hi", "mean_words", "cap_hit_share")}
        for row in rows
    ]
    page = ["# Vertical slice report (S01b tier-0 en family)", ""]
    page.append(rep.render_markdown_table(
        table_rows,
        ["cell", "n", "accuracy", "wilson_lo", "wilson_hi", "mean_words", "cap_hit_share"],
    ))
    page += ["", "## Contrasts (accuracy points)", ""]
    page.append(rep.render_markdown_table(
        [
            {"contrast": effect["label"], "estimate": effect["estimate_points"],
             "lo95": effect["lo95"], "hi95": effect["hi95"],
             "p_value": f"McNemar {round(effect['mcnemar_p'], 4)}",
             "n_shared": effect["n_shared"]},
            {"contrast": did["label"], "estimate": did["estimate_points"],
             "lo95": did["lo95"], "hi95": did["hi95"],
             "p_value": f"bootstrap {did['p_two_sided']}", "n_shared": ""},
        ],
        ["contrast", "estimate", "lo95", "hi95", "p_value", "n_shared"],
    ))
    page += ["", "## Output language fidelity (share per GlotLID label)", ""]
    fid_labels = sorted({label for row in rows for label in row["fidelity"]})
    page.append(rep.render_markdown_table(
        [
            {"cell": row["cell"],
             **{label: row["fidelity"].get(label, 0.0) for label in fid_labels}}
            for row in rows
        ],
        ["cell"] + fid_labels,
    ))
    page += ["",
             "Single replicate: the run level collapses to item resampling;",
             "intervals are slice diagnostics, not matrix findings.", ""]
    (out / "slice.md").write_text("\n".join(page), encoding="utf-8")
    bound = float(
        (series.get("analysis") or {}).get("equivalence_bound_points") or 3.0
    )
    rep.forest_plot(
        [effect["label"], did["label"]],
        [effect["estimate_points"], did["estimate_points"]],
        [effect["lo95"], did["lo95"]],
        [effect["hi95"], did["hi95"]],
        out / "contrasts.png",
        title="Slice contrasts with 95% intervals (accuracy points)",
        equivalence_bound=bound,
    )
    provenance = base.provenance(log_files)
    provenance["pins"] = _load_json(PROJECT_ROOT / "data" / "dataset_revisions.json")
    (out / "provenance.json").write_text(
        json.dumps(provenance, indent=2), encoding="utf-8")
    print(f"wrote slice.md, contrasts.png, provenance.json to {out}")
    return {"rows": rows, "effect": effect, "did": did}


if __name__ == "__main__":
    main()
