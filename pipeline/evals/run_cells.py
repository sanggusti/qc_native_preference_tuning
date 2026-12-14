"""Eval sweep runner: smoke-gate every cell, run it, log it (issue #55).

Cells come from the series registry; argv matches the planner exactly
(render via pipeline.plan.eval_argv). Live paths (subprocess, Hub, wandb,
GlotLID) sit behind injectable seams; tests use fakes.
"""

from __future__ import annotations

import re
import statistics
import subprocess
import sys
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.plan import eval_argv  # noqa: E402
from src.analysis.logs import to_correct  # noqa: E402

ANSWER_LINE = re.compile(r"^answer\s*:", re.IGNORECASE | re.MULTILINE)


def filter_cells(
    cells: list[dict[str, Any]],
    tier: int | None = None,
    benchmark: str | None = None,
    language: str | None = None,
    condition: str | None = None,
    base: str | None = None,
    replicate: int | None = None,
    train_language: str | None = None,
) -> list[dict[str, Any]]:
    """Filter expanded cells (language matches the eval language)."""
    rep = None if replicate is None else int(replicate)
    return [
        cell
        for cell in cells
        if (tier is None or cell["tier"] == tier)
        and (benchmark is None or cell["benchmark"] == benchmark)
        and (language is None or cell["eval_language"] == language)
        and (condition is None or cell["condition"] == condition)
        and (base is None or cell["base_role"] == base)
        and (rep is None or cell["replicate"] == rep)
        and (train_language is None or cell["train_language"] == train_language)
    ]


def order_cells_checkpoint_first(cells: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Group by model with en/id cells first inside each group for early abort."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for cell in cells:
        groups.setdefault(cell["model"], []).append(cell)
    ordered = []
    for model in sorted(groups):
        group = groups[model]
        ordered.extend(sorted(group, key=lambda c: (c["eval_language"] not in ("en", "id"), c["eval_language"])))
    return ordered


def should_abort_checkpoint(smoke_results: dict[str, bool]) -> bool:
    """Abort remaining cells when both en and id smokes failed."""
    return smoke_results.get("en") is False and smoke_results.get("id") is False


def smoke_gate(
    samples: list[dict[str, Any]], scorer: str
) -> tuple[bool, dict[str, Any]]:
    """Smoke verdict: plumbing must parse; a scorable zero is data, not failure.

    Choice cells pass when every sample parses (the multiple_choice solver
    reads letters itself, so ANSWER lines stay diagnostic only). Numeric
    cells keep the stricter rule: the ANSWER marker is load-bearing there.
    """
    accuracy = statistics.fmean([sample["score"] for sample in samples]) if samples else 0.0
    answer_lines = sum(1 for sample in samples if ANSWER_LINE.search(sample.get("completion", "")))
    scored = sum(1 for sample in samples if sample.get("scored", False))
    if scorer == "choice":
        passes = bool(samples) and scored == len(samples)
    else:
        passes = accuracy > 0 and answer_lines > 0
    return passes, {"accuracy": accuracy, "answer_lines": answer_lines,
                    "n": len(samples), "scored": scored}


def cell_log_dir(log_root: str, series: str, cell: dict[str, Any]) -> str:
    """One log directory per cell (no collisions across replicates/variants).

    The regression family varies train language independently of the
    eval language, so its directories carry the train language: without
    it the four train languages collide and the losers skip on the
    winner's completed marker (tier-0 fan-out incident, 2026-12-08).
    Every other family is unique without it, so their paths stay put
    and existing markers keep working.
    """
    variant = f"-{cell['eval_variant']}" if cell.get("eval_variant") else ""
    train = (
        f"-{cell['train_language']}"
        if str(cell["condition"]).startswith("regression") and cell.get("train_language")
        else ""
    )
    return str(
        Path(log_root)
        / series
        / cell["benchmark"]
        / cell["eval_language"]
        / f"{cell['condition']}{variant}{train}"
        / f"{cell['base_role']}-r{cell['replicate']}"
    )


def cell_argv(
    series: Any,
    cell: dict[str, Any],
    log_dir: str,
    limit: int | None = None,
    max_connections: int | None = None,
    pins: dict[str, dict[str, str]] | None = None,
) -> list[str]:
    """Planner argv for one cell plus log dir, smoke limit, and parallelism.

    max_connections only sets client parallelism against the served
    endpoint; at temperature 0 it cannot change greedy-decoded results.
    """
    argv = ["uv", "run", *eval_argv(series, cell, pins), "--log-dir", log_dir]
    if limit is not None:
        argv += ["--limit", str(limit)]
    if max_connections is not None:
        argv += ["--max-connections", str(max_connections)]
    return argv


def split_lid_spec(spec: str) -> tuple[str | None, str, str | None]:
    """Split a lid spec into (repo, file-or-path, revision).

    repo:file downloads from the Hub tracking main; repo:file@revision pins
    the snapshot (the revision is the substring after the last @, so repo
    file paths containing @ are unsupported). Anything without a colon is
    a local path with no revision.
    """
    if ":" not in spec:
        return None, spec, None
    repo, file = spec.split(":", 1)
    if "@" in file:
        file, revision = file.rsplit("@", 1)
        revision = revision.strip()
        if not revision:
            raise ValueError(f"lid spec has an empty revision pin: {spec!r}")
        return repo, file, revision
    return repo, file, None


def sanitize_snapshot_file(file: str) -> str:
    """Reject snapshot escapes: absolute paths, parent refs, empties."""
    cleaned = file.strip().lstrip("/")
    if not cleaned or cleaned == "." or ".." in Path(cleaned).parts:
        raise ValueError(f"lid file escapes the snapshot dir: {file!r}")
    return cleaned


def resolve_lid_path(
    spec: str, downloader: Callable[..., str] | None = None
) -> tuple[str, str | None]:
    """Model path plus the resolved snapshot commit (None for local paths)."""
    repo, file_or_path, revision = split_lid_spec(spec)
    if repo is None:
        return file_or_path, None
    if downloader is None:
        from huggingface_hub import snapshot_download

        downloader = snapshot_download
    cleaned = sanitize_snapshot_file(file_or_path)
    kwargs: dict[str, Any] = {"allow_patterns": [cleaned]}
    if revision is None:
        warnings.warn(
            f"lid spec {spec!r} has no @revision pin and tracks upstream main; "
            "pin it (repo:file@revision) for reproducible labels",
            UserWarning,
            stacklevel=3,
        )
    else:
        kwargs["revision"] = revision
    snapshot = downloader(repo, **kwargs)
    return str(Path(snapshot) / cleaned), Path(snapshot).name


def load_lid_fn(
    spec: str | None,
    downloader: Callable[..., str] | None = None,
    loader: Callable[[str], Any] | None = None,
) -> tuple[Callable[[list[str]], list[tuple[str, float]]] | None, str | None]:
    """GlotLID label fn plus snapshot commit from a spec (None keeps exports label-free).

    Specs are local paths or repo:file[@revision] resolved via
    snapshot_download (cache-hit when present, 35MB fetch when absent).
    Unpinned repo specs warn: they track upstream main across renames.
    Seams stay injectable; the loader defaults to the gate's FastTextLid.
    """
    if not spec:
        return None, None
    model_path, revision = resolve_lid_path(spec, downloader)
    if loader is None:
        from pipeline.datagenerator.gate import FastTextLid

        def loader(path: str) -> Any:  # type: ignore[no-redef]
            return FastTextLid(path)

    return loader(model_path).label, revision


def export_cell_results(
    log_path: str,
    max_tokens: int,
    lid_fn: Callable[[list[str]], list[tuple[str, float]]] | None = None,
) -> dict[str, Any]:
    """Export per-sample scores, tokens, cap hits and language labels from a log."""
    from inspect_ai.log import read_eval_log

    log = read_eval_log(log_path)
    samples = []
    completions = []
    for sample in log.samples or []:
        completion = sample.output.completion if sample.output else ""
        completions.append(completion)
        scores = {name: score.value for name, score in (sample.scores or {}).items()}
        words = len(completion.split())
        samples.append({
            "source_id": (sample.metadata or {}).get("source_id"),
            "scores": scores,
            "completion_chars": len(completion),
            "completion_words": words,
            "cap_hit_approx": words > max_tokens,
        })
    if lid_fn is not None:
        labels = lid_fn(completions)
        if len(labels) != len(samples):
            raise ValueError("lid_fn must return one (label, prob) per completion")
        for sample, (label, _) in zip(samples, labels, strict=True):
            sample["lid_label"] = label
    accuracy: dict[str, float] = {}
    for name in {key for sample in samples for key in sample["scores"]}:
        values = [
            normalized
            for sample in samples
            if name in sample["scores"]
            and (normalized := to_correct(sample["scores"][name])) is not None
        ]
        accuracy[name] = statistics.fmean(values) if values else 0.0
    return {"n": len(samples), "accuracy": accuracy, "samples": samples}


def run_name_for(cell: dict[str, Any]) -> str:
    """wandb run name from cell fields."""
    return (
        f"eval-{cell['benchmark']}-{cell['eval_language']}-{cell['condition']}-"
        f"{cell['base_role']}-r{cell['replicate']}"
    )


def maybe_log_wandb(
    project: str, run_name: str, tags: list[str], config: Any, metrics: dict[str, Any]
) -> None:
    """Log one cell via the shared tracking module (graceful when offline)."""
    from src.utils.tracking import finish, init_run, log_call, log_metrics

    handle = init_run(project, run_name, tags, config)
    log_metrics(handle, metrics)
    log_call(handle, run_name, {"config": config}, metrics)
    finish(handle)


def samples_table(export: dict[str, Any]) -> tuple[list[str], list[list[Any]]]:
    """Per-sample rows as (columns, data) for a wandb Table."""
    columns = ["source_id", "scores", "chars", "words", "cap_hit_approx", "lid_label"]
    rows = [
        [
            sample.get("source_id"),
            json_dumps(sample.get("scores", {})),
            sample.get("completion_chars"),
            sample.get("completion_words"),
            sample.get("cap_hit_approx"),
            sample.get("lid_label"),
        ]
        for sample in export.get("samples", [])
    ]
    return columns, rows


def json_dumps(value: Any) -> str:
    """Compact JSON for table cells (local import keeps collection light)."""
    import json

    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def run_command(
    argv: list[str], extra_env: dict[str, str] | None = None
) -> str:
    """Run one command, returning stdout (raises on failure)."""
    import os

    env = None
    if extra_env:
        env = dict(os.environ)
        env.update(extra_env)
    completed = subprocess.run(argv, capture_output=True, text=True, check=False, env=env)
    if completed.returncode != 0:
        raise RuntimeError(f"{' '.join(argv)} failed: {completed.stderr[-2000:]}")
    return completed.stdout


def override_model_argv(argv: list[str], api_model: str) -> list[str]:
    """Point one cell argv at a served endpoint instead of the planner model."""
    out = list(argv)
    position = out.index("--model")
    out[position + 1] = api_model
    return out


def endpoint_env(
    api_model: str, base_url: str | None, api_key: str | None = None
) -> dict[str, str]:
    """Env for a served endpoint, derived from its model arg (issue #131).

    The Inspect openai-api provider requires openai-api/<service>/<model>
    names and reads {SERVICE}_BASE_URL plus {SERVICE}_API_KEY; plain
    OPENAI_BASE_URL is ignored. vLLM needs no auth, so the key defaults to
    "EMPTY" unless the endpoint entry overrides it. Non-openai-api model
    args keep the legacy OPENAI_BASE_URL behavior.
    """
    parts = api_model.split("/")
    if len(parts) >= 3 and parts[0] == "openai-api":
        service = parts[1].upper().replace("-", "_")
        env = {f"{service}_API_KEY": api_key or "EMPTY"}
        if base_url:
            env[f"{service}_BASE_URL"] = str(base_url)
        return env
    return {"OPENAI_BASE_URL": str(base_url)} if base_url else {}


MARKER_FILES = ("completed.json", "export.json")


def newest_log(log_dir: str) -> str:
    """Most complete Inspect log under a cell directory (markers excluded).

    Killed and retried runs leave partial logs behind, so the key is sample
    count first, mtime second; unparseable files count as empty.
    """
    from inspect_ai.log import read_eval_log

    logs = [
        path
        for path in Path(log_dir).rglob("*")
        if path.is_file() and path.name not in MARKER_FILES
    ]
    if not logs:
        raise FileNotFoundError(f"no eval log under {log_dir}")

    def completeness(path: Path) -> tuple[int, float]:
        try:
            return len(read_eval_log(str(path)).samples or []), path.stat().st_mtime
        except (OSError, ValueError):
            return 0, path.stat().st_mtime

    return str(max(logs, key=completeness))


def cell_done(log_dir: str) -> bool:
    """True when a previous run completed this cell (resume marker)."""
    return (Path(log_dir) / "completed.json").exists()


def smoke_samples(log_path: str) -> list[dict[str, Any]]:
    """Per-sample score plus completion text for the smoke gate."""
    from inspect_ai.log import read_eval_log

    log = read_eval_log(log_path)
    out = []
    for sample in log.samples or []:
        scores = list((sample.scores or {}).values())
        value = scores[0].value if scores else 0
        normalized = to_correct(value)
        out.append({
            "score": normalized if normalized is not None else 0.0,
            "scored": normalized is not None,
            "completion": sample.output.completion if sample.output else "",
        })
    return out


def load_endpoints(path: str | None) -> dict[str, dict[str, str]]:
    """Endpoint map {planner model: {api_model, base_url?, api_key?}} (empty when unset)."""
    import json

    if not path:
        return {}
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def check_endpoints_covered(
    cells: list[dict[str, Any]], endpoints: dict[str, dict[str, str]]
) -> dict[str, str]:
    """Resolved {planner model: api_model} for a serve=true sweep.

    Fails loudly before the first cell when a swept model has no endpoint
    entry or the entry lacks api_model: silently falling back to the planner
    model runs local inference instead of the served checkpoint (issue #174).
    """
    resolved = {}
    for model in sorted({cell["model"] for cell in cells}):
        entry = endpoints.get(model)
        if not entry:
            raise ValueError(
                f"serve=true but no endpoint for model {model!r}; "
                f"available keys: {sorted(endpoints)}"
            )
        if "api_model" not in entry:
            raise ValueError(
                f"endpoint for model {model!r} lacks api_model: {sorted(entry)}"
            )
        resolved[model] = entry["api_model"]
    return resolved


def execute_cell(
    series: Any,
    cell: dict[str, Any],
    cfg: Any,
    endpoints: dict[str, dict[str, str]],
    pins: dict[str, dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Smoke-gate one cell, run it, export results, log to wandb."""
    from src.utils.dataset_pins import revision_for
    from src.utils.registry import load_entry

    log_dir = cell_log_dir(cfg.output_dir, series["series"], cell)
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    if cell_done(log_dir):
        print(f"skip {log_dir} (completed marker present)")
        return {"skipped": True, "log_dir": log_dir}
    scorer = str(load_entry("benchmark", cell["benchmark"]).scorer)
    argv = cell_argv(
        series, cell, log_dir, max_connections=cfg.get("max_connections"), pins=pins
    )
    extra_env: dict[str, str] = {}
    endpoint = endpoints.get(cell["model"], {})
    if endpoint:
        argv = override_model_argv(argv, endpoint["api_model"])
        base_url = endpoint.get("base_url") or cfg.base_url
        extra_env.update(
            endpoint_env(endpoint["api_model"], base_url, endpoint.get("api_key"))
        )
    run_command([*argv, "--limit", str(cfg.smoke_limit)], extra_env or None)
    passes, smoke = smoke_gate(smoke_samples(newest_log(log_dir)), scorer)
    if not passes:
        raise RuntimeError(f"smoke gate failed for {log_dir}: {smoke}")
    run_command(argv, extra_env or None)
    lid_fn, lid_revision = load_lid_fn(cfg.get("lid_model_path"))
    export = export_cell_results(
        newest_log(log_dir), int(series["generation"]["max_tokens"]),
        lid_fn=lid_fn,
    )
    with open(Path(log_dir) / "export.json", "w", encoding="utf-8") as handle:
        handle.write(json_dumps(export))
    with open(Path(log_dir) / "completed.json", "w", encoding="utf-8") as handle:
        handle.write(json_dumps({"cell": cell["condition"], "n": export["n"]}))
    revision = revision_for(pins or {}, cell["eval_dataset"])
    maybe_log_wandb(
        cfg.wandb.project,
        run_name_for(cell),
        [cell["benchmark"], cell["eval_language"], cell["condition"], cell["base_role"]],
        {"cell": cell, "log_dir": log_dir, "dataset_revision": revision,
         "lid_revision": lid_revision},
        {"accuracy": export["accuracy"], "n": export["n"], "log_dir": log_dir},
    )
    print(f"done {log_dir}: {export['accuracy']}")
    return {"skipped": False, "log_dir": log_dir, "export": export}


def main() -> None:

    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env", override=False)
    """Hydra entry point (deferred imports keep hydra out of test collection)."""
    from hydra import main as hydra_main
    from omegaconf import DictConfig

    @hydra_main(version_base=None, config_path="../../configs", config_name="eval_sweep")
    def hydra_main_fn(cfg: DictConfig) -> None:
        from src.utils.dataset_pins import check_pins_current, load_pins, sweep_repos
        from src.utils.registry import expand_matrix

        series = cfg.series
        cells = filter_cells(
            expand_matrix(series),
            cfg.filter.tier, cfg.filter.benchmark, cfg.filter.language,
            cfg.filter.condition, cfg.filter.base, cfg.filter.get("replicate"),
            cfg.filter.get("train_language"),
        )
        cells = order_cells_checkpoint_first(cells)
        print(f"Sweep {series['series']}: {len(cells)} cells (dry_run={cfg.dry_run})")
        print(f"Pre-flight: Modal serving on {cfg.gpu} with timeout {cfg.timeout}; "
              "one server per checkpoint; smoke --limit 20 gates every full run.")
        pins = load_pins()
        if cfg.dry_run:
            for cell in cells:
                log_dir = cell_log_dir(cfg.output_dir, series["series"], cell)
                print(" ".join(cell_argv(series, cell, log_dir, pins=pins)))
            return
        checked = check_pins_current(sweep_repos(cells), pins)
        print(f"dataset pins current for {len(checked)} repos (issue #180)")
        if cfg.serve and not cfg.endpoints_json:
            raise ValueError(
                "serve=true needs endpoints_json: deploy servers first "
                "(pipeline/evals/serve_modal.py), then point the sweep at them"
            )
        endpoints = load_endpoints(cfg.endpoints_json)
        if cfg.serve:
            resolved = check_endpoints_covered(cells, endpoints)
            for model, api_model in resolved.items():
                print(f"endpoint: {model} -> {api_model}")
        current_model: str | None = None
        smoke_results: dict[str, bool] = {}
        failed: list[str] = []
        for cell in cells:
            if cell["model"] != current_model:
                current_model, smoke_results = cell["model"], {}
            log_dir = cell_log_dir(cfg.output_dir, series["series"], cell)
            if cell_done(log_dir):
                print(f"skip {log_dir} (completed marker present)")
                continue
            try:
                execute_cell(series, cell, cfg, endpoints, pins=pins)
            except RuntimeError as exc:
                print(f"FAILED {log_dir}: {exc}")
                failed.append(log_dir)
                smoke_results[cell["eval_language"]] = False
            else:
                smoke_results[cell["eval_language"]] = True
            if should_abort_checkpoint(smoke_results):
                print(f"abort: en+id cells failed for {current_model}")
                break
        if failed:
            raise RuntimeError(f"{len(failed)} cells failed: {failed}")

    hydra_main_fn()


if __name__ == "__main__":
    main()
