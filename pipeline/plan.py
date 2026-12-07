"""Expand an experiment series into its matrix and the commands that run it.

    uv run python -m pipeline.plan                      # table for the default series
    uv run python -m pipeline.plan tier=0               # only the minimum publishable unit
    uv run python -m pipeline.plan format=commands stage=eval

Nothing here submits work. It exists so that the full sweep is derived from configs and
can be reviewed (and pasted into docs/experiments.md) before any paid run.
"""

from __future__ import annotations

import shlex
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from hydra import main as hydra_main
from omegaconf import DictConfig

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.registry import (  # noqa: E402
    expand_matrix,
    load_series,
    unique_datasets,
    unique_finetunes,
)

# One stage module per training backend. The managed loop is the default; `sft` is the
# transparent LoRA loop with fixed seeds used by the platform-independence check.
# Preference backends share one module; the backend name IS the method name, passed
# through as method= so no alias table can drift (S01b tier-1 method block).
PREF_ENTRY_POINT = "pipeline.training.preference_finetune"
FINETUNE_ENTRY_POINTS = {
    "autoscientist": "pipeline.training.autoscientist_finetune",
    "sft": "pipeline.training.sft_finetune",
    "kto": PREF_ENTRY_POINT,
    "dpo_sigmoid": PREF_ENTRY_POINT,
    "dpo_discopop": PREF_ENTRY_POINT,
}


def render_table(series: DictConfig, cells: list[dict]) -> str:
    finetunes = unique_finetunes(cells)
    datasets = unique_datasets(cells)
    lines = [
        f"series: {series.series}",
        f"base models: {dict(series.base_models)}",
        f"languages: {list(series.languages)}",
        f"benchmarks: {list(series.benchmarks)}",
        f"tiers: {dict((k, dict(v)) for k, v in (series.get('tiers') or {}).items())}",
        f"conditions: {list(series.active_conditions)}",
        f"replicates: {list(series.replicates)}",
        "",
        f"datasets (translated and derived): {len(datasets)}",
        f"finetune runs:                     {len(finetunes)}",
        f"eval runs:                         {len(cells)}",
        "",
        "per tier (finetunes / evals):",
    ]
    for tier in sorted({c["tier"] for c in cells}):
        n_ft = sum(1 for f in finetunes if f["tier"] == tier)
        n_ev = sum(1 for c in cells if c["tier"] == tier)
        lines.append(f"  tier {tier}: {n_ft:>3} / {n_ev:>3}")
    lines.append("")
    lines.append("finetune runs per backend:")
    for backend, count in sorted(Counter(f["backend"] for f in finetunes).items()):
        lines.append(f"  {backend:<24}{count}")
    lines.append("")
    lines.append("eval runs per condition:")
    for condition, count in sorted(Counter(c["condition"] for c in cells).items()):
        lines.append(f"  {condition:<24}{count}")
    lines.append("")
    lines.append(
        "tier benchmark  eval  variant  condition               base      train  backend        rep  model"
    )
    for cell in cells:
        lines.append(
            f"{cell['tier']:<4} {cell['benchmark']:<10} {cell['eval_language']:<5} "
            f"{cell['eval_variant'] or '-':<8} {cell['condition']:<23} {cell['base_role']:<9} "
            f"{cell['train_language'] or '-':<6} {cell['backend'] or '-':<14} "
            f"{cell['replicate']:<4} {cell['model']}"
        )
    return "\n".join(lines)


def render_commands(series: DictConfig, cells: list[dict], stage: str) -> str:
    lines: list[str] = [
        "# Entry points below are the implemented stage modules (docs/reproducibility.md 8);",
        "# run every paid command only after the AGENTS.md pre-flight checklist.",
    ]
    if stage in ("all", "datagen"):
        lines.append(
            "# datagen: one translation run per benchmark x language, plus derived eval splits"
        )
        for ds in unique_datasets(cells):
            if ds["language"] == "en" and not ds["variant"]:
                continue
            if ds["language"] == "all":
                lines.append(
                    "uv run python -m pipeline.datagenerator.pool_benchmark "
                    f"benchmark={ds['benchmark']} series={series.series} push_to_hub={ds['repo']}"
                )
                continue
            if ds["variant"]:
                lines.append(
                    "uv run python -m pipeline.datagenerator.derive_split "
                    f"benchmark={ds['benchmark']} language={ds['language']} "
                    f"variant={ds['variant']} series={series.series} push_to_hub={ds['repo']}"
                )
                continue
            lines.append(
                "uv run python -m pipeline.datagenerator.translate_benchmark "
                f"benchmark={ds['benchmark']} language={ds['language']} "
                f"series={series.series} push_to_hub={ds['repo']}"
            )
    if stage in ("all", "finetune"):
        lines.append(
            "# finetune: one run per benchmark x base x train language x backend x replicate"
        )
        for job in unique_finetunes(cells):
            module = FINETUNE_ENTRY_POINTS.get(job["backend"])
            if module is None:
                raise ValueError(f"no finetune entry point for backend {job['backend']!r}")
            method_arg = f" method={job['backend']}" if module == PREF_ENTRY_POINT else ""
            lines.append(
                f"uv run python -m {module} "
                f"series={series.series} benchmark={job['benchmark']} "
                f"base={job['base_role']} language={job['train_language']} "
                f"replicate={job['replicate']} hub_model_id={job['model']}{method_arg}"
            )
    if stage in ("all", "eval"):
        lines.append("# eval: one Inspect run per cell")
        for cell in cells:
            try:
                lines.append("uv run " + shlex.join(eval_argv(series, cell)))
            except ValueError as exc:
                lines.append(f"# cell skipped, no pin yet: {cell['eval_dataset']} ({exc})")
    return "\n".join(lines)


def eval_argv(
    series: DictConfig, cell: dict[str, Any], pins: dict[str, dict[str, str]] | None = None
) -> list[str]:
    """Executable argv for one eval cell (shared by the planner and run_cells)."""
    from src.utils.dataset_pins import load_pins, revision_for

    provider = series.naming.get("model_provider", "hf")
    argv = [
        "inspect", "eval", "src/evals/tasks/translated_benchmark.py",
        "--model", f"{provider}/{cell['model']}",  # same harness for base and finetuned cells
        "-T", f"benchmark={cell['benchmark']}",
        "-T", f"language={cell['eval_language']}",
    ]
    if cell["eval_variant"]:
        argv += ["-T", f"variant={cell['eval_variant']}"]
    # Eval reads the test split; hub_sha is repo-level so every split shares it.
    resolved = revision_for(load_pins() if pins is None else pins, cell["eval_dataset"])
    if resolved is None:
        raise ValueError(
            f"no test-split pin for {cell['eval_dataset']!r}; re-run the "
            "derive/translate push to record it (issue #180)"
        )
    argv += [
        "-T", f"dataset_repo={cell['eval_dataset']}",
        "-T", f"dataset_revision={resolved}",
        "--temperature", str(series.generation.temperature),
        "--max-tokens", str(series.generation.max_tokens),
        "--metadata", f"condition={cell['condition']}",
        "--metadata", f"train_language={cell['train_language'] or 'none'}",
        "--metadata", f"backend={cell['backend'] or 'none'}",
        "--metadata", f"base={cell['base_role']}",
        "--metadata", f"replicate={cell['replicate']}",
        "--metadata", f"series={series.series}",
    ]
    return argv


@hydra_main(version_base=None, config_path="../configs", config_name="plan")
def main(cfg: DictConfig) -> None:

    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env", override=False)
    series = load_series(cfg.series.series)
    cells = expand_matrix(series)
    if cfg.tier is not None:
        cells = [c for c in cells if c["tier"] <= int(cfg.tier)]
    if cfg.format == "commands":
        print(render_commands(series, cells, cfg.stage))
    else:
        print(render_table(series, cells))


if __name__ == "__main__":
    main()
