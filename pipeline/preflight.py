"""Pre-flight gate for paid training stages (AGENTS.md checklist, automated).

Pure checks over the resolved series plus the run request. Both training entry
points call `check_finetune_cell` before any paid call, so a misspelled Hub id,
an unbought tier, or a language that has not cleared the Phase 2 floor rule
fails fast instead of spending credits.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.registry import (  # noqa: E402
    expand_matrix,
    unique_finetunes,
    validate_series,
)


def find_finetune(
    series: Any,
    benchmark: str,
    base_role: str,
    train_language: str,
    backend: str,
    replicate: int,
) -> dict[str, Any] | None:
    """Planner-derived finetune job for a train tuple, or None when no cell needs it."""
    for job in unique_finetunes(expand_matrix(series)):
        if (
            job["benchmark"] == benchmark
            and job["base_role"] == base_role
            and job["train_language"] == train_language
            and job["backend"] == backend
            and job["replicate"] == replicate
        ):
            return job
    return None


def check_finetune_cell(
    series: Any,
    *,
    benchmark: str,
    base: str,
    language: str,
    replicate: int,
    backend: str,
    hub_model_id: str | None,
    max_tier: int,
    smoke: bool = False,
    allow_name_mismatch: bool = False,
) -> dict[str, Any]:
    """Validate one finetune run against the planner matrix; return the job.

    The cell must exist in the matrix, `hub_model_id` must equal the
    planner-derived model name exactly, the cell tier must be at or below
    `max_tier`, and the train language must be listed in
    `analysis.floor_cleared` (recorded by the Phase 2 floor rule). Smoke runs
    bypass the tier and floor gates but still require a known cell, and a
    provided Hub id must still match. Labeled deviation runs
    (allow_name_mismatch) skip only the name checks, for off-matrix
    diagnostic probes that must never be mistaken for matrix cells.
    """
    validate_series(series)
    job = find_finetune(series, benchmark, base, language, backend, replicate)
    if job is None:
        raise ValueError(
            f"no {backend} finetune cell for benchmark={benchmark} base={base} "
            f"language={language} replicate={replicate}; see pipeline.plan output"
        )
    if not allow_name_mismatch:
        if hub_model_id is not None and hub_model_id != job["model"]:
            raise ValueError(
                f"hub_model_id {hub_model_id!r} does not match the planner-derived "
                f"name {job['model']!r}; take hub_model_id from pipeline.plan"
            )
        if hub_model_id is None and not smoke:
            raise ValueError("hub_model_id is required for a real finetune run")
    elif hub_model_id is None:
        raise ValueError("deviation runs still need an explicit hub_model_id")
    if smoke:
        return job
    if job["tier"] > max_tier:
        raise ValueError(
            f"cell tier {job['tier']} is above the bought tier {max_tier}; raise "
            "max_tier only after the tier's go/no-go rule passes (methodology 11)"
        )
    cleared = list((series.get("analysis") or {}).get("floor_cleared") or [])
    if language != "all" and language not in cleared:
        raise ValueError(
            f"language {language!r} has not cleared the Phase 2 floor rule "
            f"(analysis.floor_cleared: {cleared}); record it as an amendment first"
        )
    return job
