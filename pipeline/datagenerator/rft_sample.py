"""Rejection-sampled (RFT) solution mining for approach A2 (refs #182).

Samples k native-style solutions per train question from the base model at
mixed temperatures, keeps traces whose final answer matches the target
(same rule as the eval scorer: numeric end-match, or letter match when
the row carries choices), dedups, and persists a
sidecar-shaped dataset. The sft consumer requires full coverage (checked
pre-submit, free); a partial sidecar is a coverage finding, not a training
input. RFT keeps the model's own reasoning style (Yuan et al. 2023:
LLaMA-7B GSM8K 35.9 -> 49.3), which foreign-style translated solutions do
not. With pairs=true (approach C), each row keeps one (chosen, rejected)
preference pair for offline preference methods instead of traces.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.datagenerator.translate_benchmark import (  # noqa: E402
    require_no_clobber,
    verify_row_survival,
)
from pipeline.datagenerator.translate_solutions import (  # noqa: E402
    build_sidecar_row,
    write_jsonl_atomic,
)
from src.utils.choice_prompt import (  # noqa: E402
    extract_choice_letter,
    render_choice_prompt,
)


def render_rft_prompt(
    instruction: str, question: str, choices: list[str] | None = None
) -> str:
    """Eval-style native prompt: the model continues with its own solution.

    Choice benchmarks render the options block exactly like the eval;
    mining without it repeats the S01m collapse (train never showed
    the choices, so the checkpoint never learned the format).
    """
    if choices is None:
        return f"{instruction}\n\n{question}"
    return render_choice_prompt(instruction, question, choices)


def trace_correct(
    completion: str, target: str, choices: list[str] | None = None
) -> bool:
    """Final-answer match under the eval's rule for the row's scorer."""
    if choices is not None:
        return extract_choice_letter(completion, len(choices)) == target.strip().upper()
    from inspect_ai.scorer._common import match_str

    from src.evals.tasks.translated_benchmark import normalize_numerals

    _, matched = match_str(
        value=normalize_numerals(completion, target),
        target=target,
        location="end",
        ignore_case=True,
        numeric=True,
    )
    return bool(matched)


def select_traces(
    traces: list[str],
    target: str,
    keep_per_row: int = 1,
    choices: list[str] | None = None,
) -> list[str]:
    """First `keep_per_row` distinct correct traces (deduped, order kept)."""
    kept: list[str] = []
    seen: set[str] = set()
    for trace in traces:
        if len(kept) >= keep_per_row:
            break
        if trace in seen:
            continue
        seen.add(trace)
        if trace_correct(trace, target, choices):
            kept.append(trace)
    return kept


def select_pair(
    traces: list[tuple[float, str]],
    target: str,
    choices: list[str] | None = None,
) -> tuple[tuple[float, str], tuple[float, str]] | None:
    """First correct trace plus first non-blank incorrect one (temp order).

    Traces are (temperature, text) in sampling order. The rejected
    candidate must be a genuine wrong answer: blank traces (looped past
    the cap, or whitespace-only) are degenerate negatives, never pairs.
    Rows without both sides have no pair (uncovered, never filled).

    Temp-order selection confounds temperature with correctness (chosen
    skews to low temps, rejected to higher ones), so both temps are
    returned for the row: the (C) analysis stratifies by them instead
    of pretending the pair is temp-matched.
    """
    nonblank = [(temp, trace) for temp, trace in traces if trace.strip()]
    chosen = next(
        (item for item in nonblank if trace_correct(item[1], target, choices)),
        None,
    )
    rejected = next(
        (
            item for item in nonblank
            if item[1] != (chosen[1] if chosen else None)
            and not trace_correct(item[1], target, choices)
        ),
        None,
    )
    if chosen is None or rejected is None:
        return None
    return chosen, rejected


def build_pair_row(
    source_id: str,
    language: str,
    register: str,
    target: str,
    chosen: str,
    rejected: str,
    temp_chosen: float,
    temp_rejected: float,
    blueprint_hash_value: str,
    translator_version_value: str,
    choices: list[str] | None = None,
) -> dict[str, Any]:
    """One preference-pair row (chosen = target-matching trace).

    Carries the target so GRPO-style verifiers can reward online samples
    without rejoining the train split, and both sampling temps so the
    temp-order selection confound stays measurable; the prompt
    re-renders from the train join like the SFT path.
    """
    if not rejected.strip() or trace_correct(rejected, target, choices):
        raise ValueError(f"rejected trace for {source_id} is blank or target-matching")
    if not trace_correct(chosen, target, choices):
        raise ValueError(f"chosen trace for {source_id} misses the target")
    return {
        "id": source_id,
        "language": language,
        "register": register,
        "target": target,
        "chosen": chosen,
        "rejected": rejected,
        "temp_chosen": temp_chosen,
        "temp_rejected": temp_rejected,
        "blueprint_hash": blueprint_hash_value,
        "translator_version": translator_version_value,
    }


def orchestrate(
    rows: list[dict[str, str]],
    fns: dict[float, Callable[[list[str]], list[str]]],
    keep_per_row: int,
    translator_version_value: str,
    language: str,
    register: str,
    blueprint_hash_value: str,
    chunk_size: int = 50,
    partial_path: str | Path | None = None,
    seed: tuple[dict[str, Any], ...] = (),
    pairs: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Sample, verify, and persist RFT traces with per-chunk partials.

    Rows are [{source_id, instruction, question, target}]. Each chunk
    samples every row once per temperature function (batched per temp),
    keeps the first correct distinct traces, and persists seed + verified
    rows so a crash loses at most one chunk. Rows with zero correct
    traces are reported, never filled: coverage shortfall is a finding,
    not a gap to trim. With pairs, each row keeps exactly one
    (chosen, rejected) preference pair instead (keep_per_row still
    validates to 1 but does not multiply pairs), and rows missing
    either side are uncovered.
    """
    if not rows:
        raise ValueError("refusing to sample zero rows (nothing would verify)")
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
    if not fns:
        raise ValueError("need at least one temperature function")
    if keep_per_row != 1:
        raise ValueError(
            f"keep_per_row must be 1 (equal-rows discipline; got {keep_per_row}); "
            "multi-trace rows need trace-level ids plus a consumer change first"
        )
    sidecar: list[dict[str, Any]] = []
    uncovered: list[str] = []
    sampled = 0
    empty = 0
    for start in range(0, len(rows), chunk_size):
        chunk = rows[start : start + chunk_size]
        prompts = [
            render_rft_prompt(row["instruction"], row["question"], row.get("choices"))
            for row in chunk
        ]
        per_temp = {}
        for temp, fn in sorted(fns.items()):
            texts = fn(prompts)
            verify_row_survival(len(texts), len(prompts))
            per_temp[temp] = texts
            sampled += len(texts)
            empty += sum(1 for text in texts if not text)
        if all(not text for texts in per_temp.values() for text in texts):
            raise RuntimeError(
                f"chunk {start}-{start + len(chunk)}: every trace empty across "
                f"{len(per_temp)} temperatures; systemic failure, aborting loudly"
            )
        for row, traces in zip(
            chunk,
            ([per_temp[temp][i] for temp in sorted(per_temp)] for i in range(len(chunk))),
            strict=True,
        ):
            if pairs:
                temps = sorted(per_temp)
                pair = select_pair(
                    [(temp, text) for temp, text in zip(temps, traces, strict=True)],
                    row["target"],
                    row.get("choices"),
                )
                if pair is None:
                    uncovered.append(row["source_id"])
                    continue
                (temp_chosen, chosen), (temp_rejected, rejected) = pair
                sidecar.append(
                    build_pair_row(
                        row["source_id"], language, register, row["target"],
                        chosen, rejected, temp_chosen, temp_rejected,
                        blueprint_hash_value, translator_version_value,
                        row.get("choices"),
                    )
                )
                continue
            kept = select_traces(traces, row["target"], keep_per_row, row.get("choices"))
            if not kept:
                uncovered.append(row["source_id"])
                continue
            for trace in kept:
                sidecar.append(
                    build_sidecar_row(
                        row["source_id"], "", trace, language, register,
                        blueprint_hash_value, translator_version_value,
                    )
                )
        if partial_path is not None:
            write_jsonl_atomic([*seed, *sidecar], partial_path)
        print(f"chunk {start + len(chunk)}/{len(rows)} rows sampled ({len(sidecar)} kept)")
    # n_empty counts empty traces among the n_sampled this session
    # (n_empty <= n_sampled); resumed rows contribute to neither.
    report = {
        "n_rows": len(rows),
        "n_ok": len(sidecar),
        "n_sampled": sampled,
        "n_empty": empty,
        "uncovered": uncovered,
        "coverage": (len(rows) - len(uncovered)) / len(rows) if rows else 0.0,
        "translator_version": translator_version_value,
        "blueprint_hash": blueprint_hash_value,
    }
    return sidecar, report


def rft_output_path(
    output_dir: str, benchmark: str, language: str, max_rows: int | None,
    pairs: bool = False,
) -> Path:
    """Local sidecar path; capped probes get a -rowsN suffix (never clobbers full).

    The path carries no round: a round-2 top-up needs its own output_dir,
    else require_no_clobber refuses (or overwrite clobbers round 1).
    """
    infix = "-rft-pairs" if pairs else "-rft"
    suffix = "" if max_rows is None else f"-rows{max_rows}"
    return Path(output_dir) / f"{benchmark}-{language}-train{infix}{suffix}.jsonl"


def default_rft_repo(
    naming_template: str, benchmark: str, language: str, pairs: bool = False
) -> str:
    """Conventional RFT sidecar repo: the series dataset template plus -rft."""
    from pipeline.datagenerator.derive_split import repo_id

    suffix = "-rft-pairs" if pairs else "-rft"
    return repo_id(naming_template, benchmark, language) + suffix


def rft_version(
    model: str,
    temperatures: list[float],
    pairs: bool = False,
    sample_round: int = 1,
) -> str:
    """Version stamp hashing the temperature set (resumes must match it).

    Pairs runs stamp a distinct prefix so a traces partial can never
    resume a pairs run (or vice versa), even if files are mixed by hand.
    Top-up rounds past 1 append -rN so a union of rounds never passes
    as one mining pass.
    """
    import hashlib

    digest = hashlib.sha256(",".join(str(t) for t in sorted(temperatures)).encode()).hexdigest()
    kind = "rft-pairs" if pairs else "rft"
    stamp = f"{kind}/{model}-k{len(temperatures)}-{digest[:8]}"
    if sample_round != 1:
        stamp = f"{stamp}-r{sample_round}"
    return stamp


def main() -> None:
    """Hydra entry point (deferred imports keep hydra out of test collection)."""
    from hydra import main as hydra_main
    from omegaconf import DictConfig

    @hydra_main(
        version_base=None,
        config_path="../../configs/datagenerator",
        config_name="rft_sample",
    )
    def hydra_main_fn(cfg: DictConfig) -> None:
        _run(cfg)

    hydra_main_fn()


def _run(cfg: Any) -> None:
    import time as _time

    from dotenv import load_dotenv
    from omegaconf import OmegaConf

    from pipeline.datagenerator.derive_split import repo_id, write_jsonl
    from pipeline.datagenerator.translate_benchmark import maybe_log_wandb
    from pipeline.datagenerator.translate_solutions import (
        check_partial_freshness,
        load_partial,
        push_sidecar,
        resolve_translator,
    )
    from pipeline.modal_runner.budget import estimate_usd, load_rates, record_spend
    from src.utils.registry import load_entry, load_series

    load_dotenv(PROJECT_ROOT / ".env", override=False)
    language = load_entry("language", cfg.language)
    benchmark = load_entry("benchmark", cfg.benchmark)
    series = load_series(cfg.series)
    bench_name, lang_code = benchmark["name"], language["code"]
    if cfg.input_jsonl:
        input_dataset, input_source = None, str(cfg.input_jsonl)
    else:
        input_dataset = cfg.input_dataset or repo_id(
            series.naming["hf_dataset"], bench_name, lang_code
        )
        input_source = f"{input_dataset}@train"
    rows = load_input_rows(cfg.input_jsonl, input_dataset)
    validate_rows(rows)
    if cfg.max_rows is not None:
        rows = rows[: cfg.max_rows]
    pairs_mode = bool(cfg.pairs)
    out_path = rft_output_path(cfg.output_dir, bench_name, lang_code, cfg.max_rows, pairs_mode)
    if cfg.max_rows is None:
        require_no_clobber(out_path, bool(cfg.overwrite))
    partial_path = out_path.with_name(out_path.stem + "-partial.jsonl")
    done = load_partial(partial_path)
    rates = load_rates()
    if cfg.translator != "fake":
        from pipeline.modal_runner.budget import check_budget

        status = check_budget(rates, estimate_usd(rates, cfg.gpu, cfg.timeout))
        print(f"budget ok: ${status['remaining_usd']:.2f} remaining after the planned job")
    fns = {
        float(temp): resolve_translator(
            cfg.translator, cfg.sample_model, cfg.sample_base_url,
            cfg.sample_max_tokens, float(temp), cfg.sample_api_key,
            cfg.sample_call_timeout, cfg.sample_workers, cfg.sample_retries,
            cfg.gpu, cfg.timeout, skip_budget_check=True,
            # A looped trace is a mining miss, not a fatal error: the 2B
            # base deterministically rambles past the cap on some rows.
            truncation_as_empty=True,
        )[0]
        for temp in list(cfg.temperatures)
    }
    version = rft_version(
        cfg.sample_model, [float(temp) for temp in list(cfg.temperatures)], pairs_mode,
        getattr(cfg, "sample_round", 1),
    )
    if done:
        check_partial_freshness(done, version, "rft")
        print(f"resuming: {len(done)} rows already sampled")
        rows = [row for row in rows if row["source_id"] not in done]
    est_usd = 0.0 if cfg.translator == "fake" else estimate_usd(rates, cfg.gpu, cfg.timeout)
    push_target = cfg.push_to_hub
    if push_target == "default":
        push_target = default_rft_repo(
            series.naming["hf_dataset"], bench_name, lang_code, pairs_mode
        )
    print("Pre-flight: rft_sample")
    print(f"  config: benchmark={bench_name} language={lang_code} series={cfg.series} pairs={pairs_mode}")
    print(f"  dataset verified: {len(rows)} rows from {input_source}")
    print(f"  model verified: {cfg.sample_model} ({cfg.translator})")
    print(f"  cost: ~${est_usd:.2f} est; smoke_max_rows={cfg.max_rows}")
    print(f"  persistence: push_to_hub={push_target}")
    total_rows = len(rows) + len(done)
    started = _time.monotonic()
    try:
        if not rows and done:
            print("all rows already sampled; assembling from the partial file")
            sidecar, report = [], {
                "n_rows": 0, "n_ok": 0, "n_sampled": 0, "n_empty": 0,
                "uncovered": [],
                "coverage": 1.0, "translator_version": version, "blueprint_hash": "rft",
            }
        else:
            sidecar, report = orchestrate(
                rows, fns, int(cfg.keep_per_row), version,
                lang_code, language["translation_register"], "rft",
                chunk_size=int(cfg.sample_chunk_size),
                partial_path=partial_path, seed=tuple(done.values()),
                pairs=pairs_mode,
            )
    finally:
        if cfg.translator != "fake":
            record_spend(
                rates, cfg.gpu, _time.monotonic() - started,
                f"rft-{bench_name}-{lang_code}{'-pairs' if pairs_mode else ''}", version,
            )
    merged = [*done.values(), *sidecar]
    merged_ids = {row["id"] for row in merged}
    all_ids = {row["source_id"] for row in rows} | set(done)
    final_uncovered = sorted(all_ids - merged_ids)
    final_coverage = len(merged_ids) / total_rows if total_rows else 0.0
    path = write_jsonl(merged, out_path)
    print(f"Wrote {len(merged)} rows to {path} (coverage {final_coverage:.3f}, "
          f"{report['n_empty']} empty traces this session)")
    if final_uncovered:
        print(f"uncovered ({len(final_uncovered)}): {final_uncovered[:10]}")
    if push_target:
        print(f"Pushed to {push_sidecar(merged, push_target, bool(cfg.overwrite))}")
    maybe_log_wandb(
        series.naming["wandb_project"],
        f"datagen-{bench_name}-{lang_code}-rft{'-pairs' if pairs_mode else ''}",
        [bench_name, lang_code, series["series"]],
        OmegaConf.to_container(cfg, resolve=True),
        {"n_rows": len(merged), "coverage": final_coverage,
         "n_empty_session": report["n_empty"],
         "push_to_hub": push_target, "translator_version": version},
    )


def load_input_rows(input_jsonl: str | None, input_dataset: str | None) -> list[dict[str, Any]]:
    """Train rows as [{source_id, instruction, question, target}] (exactly one input).

    Choice benchmarks also carry `choices` (else None): mining and
    verification follow the row's own scorer.
    """
    import json

    if bool(input_jsonl) == bool(input_dataset):
        raise ValueError("pass exactly one of input_jsonl or input_dataset")
    if input_jsonl:
        with open(input_jsonl, encoding="utf-8") as handle:
            raw = [json.loads(line) for line in handle if line.strip()]
    else:
        from datasets import load_dataset

        assert input_dataset is not None
        raw = [dict(row) for row in load_dataset(input_dataset, split="train")]
    rows = []
    for row in raw:
        for column in ("instruction", "question", "target"):
            if column not in row:
                raise KeyError(f"row lacks {column!r}; got {sorted(row)}")
        if "id" not in row:
            raise KeyError(f"row lacks the id column; got {sorted(row)}")
        choices = row.get("choices")
        rows.append(
            {
                "source_id": str(row["id"]),
                "instruction": str(row["instruction"]),
                "question": str(row["question"]),
                "target": str(row["target"]),
                "choices": [str(text) for text in choices] if choices else None,
            }
        )
    return rows


def validate_rows(rows: list[dict[str, Any]]) -> None:
    """Upfront checks (free): unique ids, non-empty prompts and targets."""
    seen: set[str] = set()
    for row in rows:
        if row["source_id"] in seen:
            raise ValueError(f"duplicate id {row['source_id']}")
        seen.add(row["source_id"])
        if not row["instruction"].strip() or not row["question"].strip():
            raise ValueError(f"empty prompt for {row['source_id']}")
        choices = row.get("choices")
        if choices is not None and (
            len(choices) < 2 or not all(text.strip() for text in choices)
        ):
            raise ValueError(f"bad choices for {row['source_id']}")
        if not row["target"].strip():
            raise ValueError(f"empty target for {row['source_id']}")


if __name__ == "__main__":
    main()
