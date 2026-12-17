"""Hub cards for every project model and dataset (buy-B finishing work).

Renders README.md cards from repo sources only: matrix cells, sweep
export.json files, dataset pins, series constants, adapter configs and
Hub metadata. No hand numbers. Run:

    uv run python -m pipeline.cards.cards --out-dir cards
    uv run python -m pipeline.cards.cards --out-dir cards --push

Existing substantive cards are preserved: generated sections replace
only the text between the marker lines.
"""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any

MARKER_BEGIN = "<!-- qc-cards:begin -->"
MARKER_END = "<!-- qc-cards:end -->"

STUB_NEEDLE = "More Information Needed"

MODEL_CARD_SERIES = [
    "s01_language_medium",
    "s01a_language_medium",
    "s01b_language_medium",
    "s01c_language_medium",
    "s01m_language_medium",
    "s01_extended",
]

OTHER_PROJECT_MODEL_RES = [
    r"^sanggusti/aya-expanse-",
    r"^sanggusti/tinyaya73-",
    r"^sanggusti/tayavision-",
    r"^sanggusti/lunar_lander",
    r"^sanggusti/dmb-qwen",
    r"^sanggusti/.*flywheel",
]
OTHER_PROJECT_DATASET_RES = [
    r"^sanggusti/aya7[34]-replays$",
    r"^sanggusti/.*flywheel",
    r"^sanggusti/hsea-",
    r"^sanggusti/peatforest-",
    r"^sanggusti/synthvision-",
]

METHOD_LABELS = {
    "sft": "RFT-SFT (LoRA)",
    "kto": "KTO",
    "dpo": "DPO (sigmoid)",
    "dpo_sigmoid": "DPO (sigmoid)",
    "discopop": "DiscOpop (DPO + SFT loss on chosen)",
    "dpo_discopop": "DiscOpop (DPO + SFT loss on chosen)",
    "grpo": "GRPO",
    "orpo": "ORPO",
    "ipo": "IPO",
    "pref": "preference method (see run name)",
}

CONDITION_GLOSS = {
    "native": "native (train and eval language match)",
    "english_anchor": "English anchor (trained on en)",
    "indonesian_anchor": "Indonesian pivot (trained on id)",
    "native_contrast": "native, contrast base",
    "english_anchor_contrast": "English anchor, contrast base",
    "native_kto": "native KTO checkpoint",
    "native_dpo_sigmoid": "native DPO-sigmoid checkpoint",
    "native_dpo_discopop": "native DiscOpop checkpoint",
    "native_pro1": "native on the pro1 re-instantiation",
    "round_trip": "round-trip eval split",
    "regression": "English regression (forgetting check)",
    "regression_kto": "English regression, KTO checkpoint",
    "regression_dpo_sigmoid": "English regression, DPO checkpoint",
    "regression_dpo_discopop": "English regression, DiscOpop checkpoint",
}


def in_scope_repo(repo_id: str, patterns: list[str]) -> bool:
    """True unless the id matches an other-project exclusion."""
    return not any(re.match(pat, repo_id) for pat in patterns)


def split_frontmatter(text: str) -> tuple[str | None, str]:
    """Split README text into (YAML frontmatter, body)."""
    if not text.startswith("---"):
        return None, text
    end = text.find("\n---", 3)
    if end < 0:
        return None, text
    return text[: end + 4], text[end + 4:].lstrip("\n")


def existing_body_kind(text: str) -> str:
    """Classify an existing README: stub, empty, generated or substantive."""
    if MARKER_BEGIN in text:
        return "generated"
    _front, body = split_frontmatter(text)
    prose = re.sub(r"<!--.*?-->", "", body, flags=re.DOTALL).strip()
    if len(prose) < 300:
        return "empty"
    if STUB_NEEDLE in text:
        return "stub"
    return "substantive"


def merge_card(existing: str | None, generated: str) -> str:
    """Combine an existing README with generated text (idempotent).

    Stubs and empties are replaced wholesale. Generated sections in a
    substantive card are replaced between the markers; otherwise the
    generated card is appended after the existing body.
    """
    if not existing:
        return generated
    kind = existing_body_kind(existing)
    if kind in ("stub", "empty"):
        return generated
    if kind == "generated":
        pattern = re.compile(
            re.escape(MARKER_BEGIN) + r".*?" + re.escape(MARKER_END),
            re.DOTALL,
        )
        merged = pattern.sub(
            generated[generated.index(MARKER_BEGIN):], existing, count=1)
        new_front, _new_body = split_frontmatter(generated)
        if new_front:
            _old_front, merged_body = split_frontmatter(merged)
            merged = f"{new_front}\n{merged_body}"
        return merged
    front, body = split_frontmatter(existing)
    new_front, new_body = split_frontmatter(generated)
    if new_front and front:
        return f"{front}\n{body.rstrip()}\n\n{new_body}"
    if new_front:
        return f"{new_front}\n{body.rstrip()}\n\n{new_body}"
    joined = body.rstrip() + "\n\n" + generated
    return f"{front}\n{joined}" if front else joined


def fmt_ci(lo: float, hi: float) -> str:
    """Compact 95% interval in accuracy points."""
    return f"[{lo:.3f}, {hi:.3f}]"


def parse_model_id(model_id: str) -> dict[str, Any]:
    """Best-effort fields from a project model id (Nones when absent)."""
    short = model_id.split("/", 1)[-1]
    info: dict[str, Any] = {
        "id": model_id, "dev": short.startswith("dev-"),
        "benchmark": None, "train_language": None, "series": None,
        "base_slug": None, "method": None, "replicate": None,
    }
    bench = re.match(r"(?:dev-)?(gsm8k|medpool)-([a-z]+)-", short)
    if bench:
        info["benchmark"], info["train_language"] = bench.groups()
    series = re.search(r"(s01[a-z]?(?:_language_medium)?)", short)
    if series:
        name = series.group(1)
        stem = Path(__file__).resolve().parents[2] / "configs" / "series"
        if not (stem / f"{name}.yaml").exists() and (
                stem / f"{name}_language_medium.yaml").exists():
            name = f"{name}_language_medium"
        info["series"] = name
    base = re.search(r"(qwen35-2b|llama32-3b|gemma3-4b|qwen25-[0-9.]+b)", short)
    if base:
        info["base_slug"] = base.group(1)
    specific = re.search(
        r"-(dpo_discopop|discopop|dpo_sigmoid|kto|sft|grpo|orpo|ipo|1epoch)[-_]",
        short)
    if specific:
        token = specific.group(1)
        info["method"] = "sft" if token == "1epoch" else token
    else:
        generic = re.search(r"-(pref)-r?(\d+)$", short)
        if generic:
            info["method"] = "pref"
    rep = re.search(r"-r(\d+)$", short)
    if rep:
        info["replicate"] = int(rep.group(1))
    return info


def render_model_card(info: dict[str, Any]) -> str:
    """README.md for one finetuned model from collected fields."""
    method = METHOD_LABELS.get(
        info.get("method") or "", info.get("method") or "method not recorded")
    series_label = info.get("series") or "unregistered dev run"
    title_bits = [
        bit for bit in [
            info.get("benchmark"), info.get("train_language"), method,
            info.get("base_model"), info.get("series"),
            f"r{info['replicate']}" if info.get("replicate") else None,
        ] if bit
    ]
    tags = ["low-resource", "indonesian-languages", "preference-tuning", "research"]
    if info.get("lora_r"):
        tags += ["lora"]
    if info.get("method"):
        tags += [str(info["method"]).replace("dpo_discopop", "discopop")]
    lines = [
        "---",
        "license: mit",
        f"language: [{info.get('train_language')}]" if info.get("train_language") else "language: [en]",
        "library_name: transformers",
        "tags:",
        *[f"- {tag}" for tag in tags],
        f"base_model: {info['base_model']}" if info.get("base_model") else None,
        f"datasets: [{info['train_dataset']}]" if info.get("train_dataset") else None,
        "---",
        "",
        MARKER_BEGIN,
        f"# {' '.join(title_bits)}",
        "",
        f"Finetuned checkpoint from the native-preference-tuning study "
        f"({series_label}). "
        f"Train language `{info.get('train_language')}`, method {method}, "
        f"base `{info.get('base_model')}`"
        + (f", seed {info['seed']}" if info.get("seed") is not None else "")
        + ".",
        "",
        "## Training data",
        "",
    ]
    training_rows = info.get("training_rows", [])
    if training_rows:
        lines += ["| Dataset | Revision | Rows | Coverage |", "|---|---|---|---"]
        for row in training_rows:
            lines.append(
                f"| `{row['dataset']}` | `{row.get('revision', 'unpinned')}` "
                f"| {row.get('rows') if row.get('rows') is not None else '?'} "
                f"| {row.get('coverage', '?')} |")
    else:
        lines.append("Training data not recorded in the repo for this run.")
    lines += ["", "## Hyperparameters", ""]
    hyper = info.get("hyperparams", {})
    if hyper:
        lines += ["| Parameter | Value |", "|---|---|"]
        lines += [f"| {key} | {hyper[key]} |" for key in sorted(hyper)]
    else:
        lines.append("Not recorded in the repo for this run (dev checkpoint).")
    lines += ["", "## Evaluation", ""]
    evals = info.get("eval_rows", [])
    if evals:
        decoding = (
            f"temperature {info['temperature']}, max tokens "
            f"{info['max_tokens']}"
            if info.get("temperature") is not None
            and info.get("max_tokens") is not None
            else "decoding not recorded")
        reference = (
            "Base reference is the pinned base evaluated on the same split; "
            "delta is checkpoint minus base in accuracy points."
            if any(row.get("base") for row in evals)
            else "No base reference available (dev evals outside the matrix).")
        lines += [
            f"Scorer `{info.get('scorer', 'numeric_match_locale')}` "
            f"(primary), decoding {decoding}. Intervals are Wilson 95%. "
            f"{reference}",
            "",
            "| Eval | Condition | Accuracy | n | Base | Delta | Eval data |",
            "|---|---|---|---|---|---|---|",
        ]
        for row in evals:
            lines.append(
                f"| {row['eval']} | {row['condition']} "
                f"| {row['accuracy']:.4f} {fmt_ci(*row['ci'])} | {row['n']} "
                f"| {row.get('base') or '?'} | {row.get('delta') or '?'} "
                f"| `{row['dataset']}@{row['revision'][:8]}` |")
    else:
        lines.append("No evals of this checkpoint found in `logs/` (unevaluated).")
    flags = info.get("limitation_flags", [])
    lines += ["", "## Limitations", ""]
    if flags:
        lines += [f"- {flag}" for flag in flags]
    else:
        lines.append("- Research artifact; see the study reports for scope.")
    lines += [
        "",
        "## Lineage",
        "",
        f"- Series config: `configs/series/{info['series']}.yaml`"
        if info.get("series") else
        "- Series config: none (dev run outside the registry)",
        "- Training data pins: `data/dataset_revisions.json`",
        "- Eval exports: `logs/<series>/<benchmark>/<lang>/<condition>/`",
        "- Study ledger: `docs/experiments.md` section 3",
        "",
        MARKER_END,
        "",
    ]
    return "\n".join(line for line in lines if line is not None)


DATASET_DERIVATION = {
    "flores200-calibration": "FLORES-200 devtest (1012 sentences) translated with the pinned blueprint route.",
    "gsm8k": "gsm8k train subset (1000) + test (1319) translated; test carries the canary column and the mgsm tag (250 items).",
    "gsm8k-rt": "NLLB back-translation of the language test into English with a fidelity column.",
    "gsm8k-pro1": "Threaded re-instantiation of the solved test subset (pro1 v2).",
    "gsm8k-rft": "RFT reasoning traces sampled from the pinned base (partial by construction).",
    "gsm8k-rft-pairs": "Preference pairs built from RFT traces (chosen/rejected).",
    "gsm8k-solutions": "Reference solution set (see schema).",
    "medpool": "medpool train (1000) + test (250) translated.",
    "gsm8k-gate-reports": "Translation gate verdicts incl. admission-step0.json.",
}


def dataset_derivation_key(dataset_id: str) -> str:
    """Derivation-table key from a dataset id suffix."""
    short = dataset_id.split("/", 1)[-1]
    for suffix in ("-rft-pairs", "-rt", "-pro1", "-rft", "-solutions"):
        if short.endswith(suffix) or f"{suffix}-" in short:
            base = "gsm8k" if short.startswith("gsm8k") else "medpool"
            return f"{base}{suffix}" if base == "gsm8k" else base
    if short.startswith("flores200-calibration"):
        return "flores200-calibration"
    if short.startswith("gsm8k-gate"):
        return "gsm8k-gate-reports"
    if short.startswith("gsm8k"):
        return "gsm8k"
    if short.startswith("medpool"):
        return "medpool"
    return ""


def render_dataset_card(info: dict[str, Any]) -> str:
    """README body for one dataset from collected fields."""
    lines = [
        MARKER_BEGIN,
        f"# {info['id']}",
        "",
        info.get("derivation", "Project dataset (see schema)."),
        "",
    ]
    splits = info.get("splits", [])
    if splits:
        lines += ["## Splits", "", "| Split | Rows |", "|---|---|"]
        for split in splits:
            rows = split["rows"] if split["rows"] is not None else "?"
            lines.append(f"| {split['name']} | {rows} |")
    elif info.get("files"):
        lines += ["## Files (no tabular splits)", ""]
        lines += [f"- `{name}`" for name in info["files"][:30]]
    else:
        lines += ["## Splits", "", "Row counts unavailable from Hub metadata."]
    pins = info.get("pins", {})
    lines += ["", "## Revision pins (`data/dataset_revisions.json`)", ""]
    if pins:
        lines += ["| Split | Revision |", "|---|---|"]
        lines += [f"| {name} | `{pins[name]}` |" for name in sorted(pins)]
    else:
        lines.append("Unpinned (legacy or superseded dataset).")
    flags = info.get("flags", [])
    lines += ["", "## Flags", ""]
    if flags:
        lines += [f"- {flag}" for flag in flags]
    else:
        lines.append("- None recorded.")
    lines += [
        "",
        "## Lineage",
        "",
        "- Coverage report: `docs/datasets.md`",
        "- Study ledger: `docs/experiments.md` section 3",
        "",
        MARKER_END,
        "",
    ]
    return "\n".join(lines)


def retry(call, tries: int = 3, base_sleep: float = 2.0):
    """Retry a Hub call with backoff (rate-limit tolerant bulk push)."""
    last: Exception | None = None
    for attempt in range(tries):
        try:
            return call()
        except Exception as exc:  # noqa: BLE001 - retry then report
            last = exc
            time.sleep(base_sleep * (attempt + 1))
    raise last  # type: ignore[misc]


def load_matrix_cells() -> dict[str, list[dict[str, Any]]]:
    """Hub model id -> matrix cells (series name attached to each cell)."""
    from src.utils.registry import expand_matrix, load_series

    by_model: dict[str, list[dict[str, Any]]] = {}
    for name in MODEL_CARD_SERIES:
        try:
            series = load_series(name)
        except Exception:  # noqa: BLE001 - unregistered series file
            continue
        for cell in expand_matrix(series):
            model = cell.get("model") or ""
            if not model.startswith("sanggusti/"):
                continue
            enriched = dict(cell)
            enriched["series"] = str(series["series"])
            by_model.setdefault(model, []).append(enriched)
    return by_model


def primary_scorers(benchmark: str) -> list[str]:
    """Candidate primary scorers: locale first, then registry (medpool: choice)."""
    from src.utils.registry import load_entry

    try:
        registry = str(load_entry("benchmark", benchmark).scorer)
    except Exception:  # noqa: BLE001 - unregistered benchmark
        registry = ""
    ordered = ["numeric_match_locale", registry, "choice", "match"]
    return list(dict.fromkeys(key for key in ordered if key))


def export_stats(log_dir: str, benchmark: str) -> dict[str, Any] | None:
    """Accuracy, Wilson CI, n and scorer from one cell export.json."""
    import json

    from src.analysis.inference import wilson_interval
    from src.analysis.logs import to_correct

    path = Path(log_dir) / "export.json"
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    present = set()
    for sample in data.get("samples", []):
        present.update(sample.get("scores", {}))
    present.update(data.get("accuracy", {}))
    scorer = next((key for key in primary_scorers(benchmark)
                   if key in present), None)
    if scorer is None:
        return None
    scores = data.get("samples", [])
    if scores:
        vals = [to_correct(s["scores"][scorer]) for s in scores
                if scorer in s.get("scores", {})]
        n, k = len(vals), sum(vals)
    else:
        n = int(data["n"])
        k = round(float(data["accuracy"][scorer]) * n)
    if n == 0:
        return None
    lo, hi = wilson_interval(k, n)
    return {"accuracy": k / n, "ci": (lo, hi), "n": n, "scorer": scorer}


BASE_FALLBACK_SERIES = ["s01b_language_medium", "s01m_language_medium",
                        "s01a_language_medium"]


def base_reference(series: str, benchmark: str, lang: str, role: str,
                   variant: str | None, base_model: str | None,
                   root: str = "logs") -> dict[str, Any] | None:
    """Base-cell stats on the same split (None when the cell never ran).

    Falls back across same-base series (s01 is gemma-era and excluded);
    paths reuse the sweep log-dir builder, never hand-joined strings.
    Unknown base stays on the home series (fail closed, no cross-base
    fallback).
    """
    from pipeline.evals.run_cells import cell_log_dir
    from src.utils.registry import load_series

    cond = "base_pro1" if variant == "pro1" else "base"
    cell = {"benchmark": benchmark, "eval_language": lang, "condition": cond,
            "eval_variant": variant, "train_language": None,
            "base_role": role, "replicate": 0}
    names = [series] if base_model is None else [
        series, *[s for s in BASE_FALLBACK_SERIES if s != series]]
    for name in names:
        try:
            candidate = load_series(name)
        except Exception:  # noqa: BLE001 - unregistered series file
            continue
        if (base_model is not None and candidate.get("base_models", {}).get(
                role) != base_model):
            continue
        stats = export_stats(
            cell_log_dir(root, str(candidate["series"]), cell), benchmark)
        if stats is not None:
            return stats
    return None


def hyperparams_for(series: Any, method: str | None) -> dict[str, Any]:
    """Series hyperparams for one method (LoRA shape shared)."""
    sft = dict(series.get("sft", {}).get("hyperparams", {}) or {})
    if method in (None, "", "sft"):
        return sft
    methods = dict(series.get("pref", {}).get("methods", {}) or {})
    key = {"dpo": "dpo_sigmoid", "discopop": "dpo_discopop"}.get(method, method)
    spec = dict(methods.get(key, {}) or {})
    merged = dict(sft)
    merged.update(spec)
    return merged


def collect_model_info(model_id: str, ctx: dict[str, Any]) -> dict[str, Any]:
    """Assemble every card field for one model from repo sources."""
    from src.utils.dataset_pins import revision_for
    from src.utils.registry import load_series

    parsed = parse_model_id(model_id)
    pins = ctx["pins"]
    cells = ctx["matrix_cells"].get(model_id, [])
    series_name = cells[0]["series"] if cells else parsed["series"]
    try:
        series = load_series(series_name) if series_name else None
    except Exception:  # noqa: BLE001 - dev run outside the registry
        series = None
    train_lang = cells[0].get("train_language") if cells else parsed["train_language"]
    benchmark = cells[0].get("benchmark") if cells else parsed["benchmark"]
    replicate = cells[0].get("replicate") if cells else parsed["replicate"]
    method_cell = cells[0].get("backend") if cells else parsed["method"]
    method = method_cell or ("sft" if cells else None)
    base_role = cells[0].get("base_role", "primary") if cells else "primary"
    base_model = None
    if series is not None:
        base_model = series.get("base_models", {}).get(base_role)
    adapter = ctx["adapter_configs"].get(model_id, {})
    base_model = adapter.get("base_model_name_or_path") or base_model
    seed = None
    if series is not None and cells and replicate:
        seeds = list(series.get("sft", {}).get("seeds", []) or [])
        seed = seeds[replicate - 1] if 0 < replicate <= len(seeds) else None
    train_dataset = None
    if cells and benchmark and train_lang and method and method not in ("grpo",):
        suffix = "-rft-pairs" if method not in ("sft",) else "-rft"
        train_dataset = f"sanggusti/{benchmark}-{train_lang}{suffix}"
    training_rows: list[dict[str, Any]] = []
    if train_dataset:
        rows = ctx["dataset_rows"].get(train_dataset)
        training_rows.append({
            "dataset": train_dataset,
            "revision": (revision_for(pins, train_dataset, "train")
                         or "unpinned"),
            "rows": rows if rows is not None else "?",
            "coverage": f"{rows / 1000:.3f}" if rows else "?",
        })
    hyper = hyperparams_for(series, method) if series is not None and cells else {}
    if adapter.get("r") is not None:
        hyper["lora_r"] = adapter["r"]
    for key in ("lora_alpha", "lora_dropout", "target_modules"):
        if adapter.get(key) is not None:
            hyper.setdefault(key, adapter[key])
    scorer = "numeric_match_locale"
    temperature: float | None = None
    max_tokens: int | None = None
    if series is not None and cells:
        gen = series.get("generation", {})
        temperature = float(gen.get("temperature", 0.0))
        max_tokens = int(gen.get("max_tokens", 2048))
    eval_rows: list[dict[str, Any]] = []
    if cells and benchmark:
        for cell in sorted(cells, key=lambda c: (
                str(c.get("eval_language")), str(c.get("condition")))):
            from pipeline.evals.run_cells import cell_log_dir

            log_dir = cell_log_dir("logs", cell["series"], cell)
            stats = export_stats(log_dir, benchmark)
            if stats is None:
                continue
            scorer = stats["scorer"]
            eval_lang = str(cell["eval_language"])
            variant = cell.get("eval_variant")
            base = base_reference(
                cell["series"], benchmark, eval_lang, base_role,
                str(variant) if variant else None, base_model)
            base_acc = round(base["accuracy"], 4) if base else None
            eval_rows.append({
                "eval": eval_lang + (f" ({variant})" if variant else ""),
                "condition": CONDITION_GLOSS.get(
                    str(cell["condition"]), str(cell["condition"])),
                "accuracy": stats["accuracy"], "ci": stats["ci"],
                "n": stats["n"],
                "base": f"{base_acc:.4f}" if base_acc is not None else None,
                "delta": (f"{100 * (stats['accuracy'] - base['accuracy']):+.2f}"
                          if base else None),
                "dataset": str(cell["eval_dataset"]),
                "revision": (revision_for(pins, str(cell["eval_dataset"]))
                             or "unpinned"),
            })
    else:
        for row in ctx["dev_evals"].get(model_id, []):
            eval_rows.append(row)
    flags: list[str] = []
    if parsed["dev"]:
        flags.append("Dev checkpoint (pilot/smoke run); hyperparameters beyond "
                     "the adapter config are not recorded in the repo.")
    if series is not None and train_lang:
        cleared = list(series.get("analysis", {}).get("floor_cleared", []) or [])
        provisional = list(series.get("pool_exclude", []) or [])
        if train_lang in provisional:
            flags.append(
                f"Train language `{train_lang}` is provisional "
                f"(pool_exclude, LID below the 0.90 bar).")
        elif train_lang not in cleared and train_lang != "en":
            flags.append(
                f"Train language `{train_lang}` is not in floor_cleared "
                f"{cleared}.")
    if not eval_rows:
        if cells:
            flags.append("Unevaluated: matrix cells planned but never run "
                         "(no sweep exports).")
        else:
            flags.append("Unevaluated: no sweep exports reference this "
                         "checkpoint.")
    if series is not None and training_rows and training_rows[0]["rows"] != "?":
        floor_block = "sft" if method in ("sft", None) else "pref"
        floor = float(series.get(floor_block, {}).get("min_coverage", 0.0) or 0.0)
        coverage = float(training_rows[0]["coverage"])
        if floor and coverage < floor:
            flags.append(
                f"Train data below the coverage floor ({coverage:.3f} vs "
                f"{floor}); its matrix cells are pin-blocked.")
    return {
        "id": model_id, "benchmark": benchmark,
        "train_language": train_lang, "series": series_name,
        "base_model": base_model, "method": method, "replicate": replicate,
        "seed": seed, "train_dataset": train_dataset,
        "training_rows": training_rows, "hyperparams": hyper,
        "lora_r": adapter.get("r"),
        "scorer": scorer, "temperature": temperature,
        "max_tokens": max_tokens, "eval_rows": eval_rows,
        "limitation_flags": flags,
    }


def hub_model_id_from_eval_model(eval_model: str) -> str | None:
    """Extract a sanggusti Hub id from an Inspect model string."""
    text = eval_model.strip()
    for prefix in ("hf/", "openai-api/"):
        if text.startswith(prefix):
            text = text[len(prefix):]
    parts = text.split("/")
    if parts[0] == "sanggusti" and len(parts) >= 2:
        return "/".join(parts[:2])
    if len(parts) >= 3 and parts[1] == "sanggusti":
        return "/".join(parts[1:3])
    return None


def dev_eval_scan(matrix_dirs: set[str]) -> dict[str, list[dict[str, Any]]]:
    """Eval rows per model from .eval logs outside matrix cell dirs."""
    from inspect_ai.log import read_eval_log

    from src.analysis.inference import wilson_interval

    found: dict[str, list[dict[str, Any]]] = {}
    for path in sorted(Path("logs").rglob("*.eval")):
        if str(path.parent) in matrix_dirs:
            continue
        try:
            log = read_eval_log(str(path))
        except Exception:  # noqa: BLE001 - corrupt or partial log
            continue
        model_id = hub_model_id_from_eval_model(log.eval.model)
        if not model_id or not in_scope_repo(model_id, OTHER_PROJECT_MODEL_RES):
            continue
        args = dict(log.eval.task_args or {})
        if args.get("benchmark") not in ("gsm8k", "medpool"):
            continue
        n = len(log.samples or [])
        if n <= 20:
            continue  # smoke run, not a full eval
        scores = log.results.scores if log.results else []
        by_name = {score.name: score for score in scores if score.metrics}
        pick = next((name for name in
                     primary_scorers(str(args.get("benchmark")))
                     if name in by_name), None)
        if pick is None:
            continue
        acc = float(by_name[pick].metrics["accuracy"].value)
        k = round(acc * n)
        lo, hi = wilson_interval(k, n)
        key = (args.get("benchmark"), args.get("language"), args.get("variant"))
        rows = found.setdefault(model_id, [])
        rows = [row for row in rows if row["_key"] != key]  # latest wins
        lang = str(args.get("language"))
        rows.append({
            "_key": key,
            "eval": lang + (f" ({args['variant']})" if args.get("variant") else ""),
            "condition": "dev eval (outside the matrix)",
            "accuracy": k / n, "ci": (lo, hi), "n": n,
            "base": None, "delta": None,
            "dataset": str(args.get("dataset_repo") or "?"),
            "revision": str(args.get("dataset_revision") or "unpinned"),
        })
        found[model_id] = rows
    for rows in found.values():
        for row in rows:
            row.pop("_key", None)
    return found


SUPERSEDED_DATASETS = {
    **{f"sanggusti/math-qa-{lang}": f"sanggusti/medpool-{lang}"
       for lang in ("ace", "ban", "bjn", "bug", "id", "jv", "min", "su")},
    **{f"sanggusti/medical-qa-{lang}": f"sanggusti/medpool-{lang}"
       for lang in ("ace", "ban", "bjn", "bug", "id", "jv", "min", "su")},
}


def collect_dataset_info(dataset_id: str, ctx: dict[str, Any]) -> dict[str, Any]:
    """Assemble every card field for one dataset."""
    from src.utils.dataset_pins import load_pins

    pins = load_pins().get(dataset_id, {})
    meta = ctx["dataset_meta"].get(dataset_id, {})
    splits = [{"name": name, "rows": rows}
              for name, rows in sorted(meta.get("splits", {}).items())]
    key = dataset_derivation_key(dataset_id)
    derivation = DATASET_DERIVATION.get(key, "Project dataset (see schema).")
    flags: list[str] = []
    if dataset_id in SUPERSEDED_DATASETS:
        target = SUPERSEDED_DATASETS[dataset_id]
        derivation = (f"Superseded: renamed Nov 30 to `{target}` "
                      f"(identical rows); use that repo.")
        flags.append(f"Superseded by `{target}`.")
    short = dataset_id.split("/", 1)[-1]
    lang = short.split("-")[1] if "-" in short else ""
    series = ctx.get("series_s01c")
    if series is not None and key in ("gsm8k-rft", "gsm8k-rft-pairs"):
        floor = float(series.get(
            "sft" if key == "gsm8k-rft" else "pref", {}).get(
            "min_coverage", 0.0))
        rows = meta.get("splits", {}).get("train", 0)
        coverage = rows / 1000 if rows else 0.0
        verdict = "CLEAR" if coverage >= floor else "BELOW FLOOR"
        flags.append(
            f"Coverage {coverage:.3f} vs floor {floor} ({verdict}); "
            f"below-floor data pin-blocks its matrix cells.")
    if series is not None and lang in list(series.get("pool_exclude", []) or []):
        flags.append(f"Language `{lang}` is provisional "
                     f"(pool_exclude, LID below the 0.90 bar).")
    return {
        "id": dataset_id, "derivation": derivation, "splits": splits,
        "pins": dict(pins), "flags": flags,
        "files": meta.get("files", []),
    }


def splits_from_cardinfo(info) -> dict[str, int | None]:
    """Split -> row counts from a Hub dataset_info response."""
    card = info.cardData or {}
    nested = card.get("dataset_info") or {}
    entries = nested.get("splits") or card.get("splits") or []
    return {entry.get("name"): entry.get("num_examples") for entry in entries
            if entry.get("name")}


def backfill_dataset_counts(list_api, repo_id: str, ctx: dict[str, Any]) -> None:
    """Row counts for datasets without viewer metadata (parquet/files)."""
    try:
        files = retry(lambda: list_api.list_repo_files(
            repo_id, repo_type="dataset"))
    except Exception:  # noqa: BLE001 - Hub hiccup, card notes it
        return
    ctx["dataset_meta"][repo_id]["files"] = [
        name for name in files if not name.startswith(".")]
    shards = sorted(name for name in files
                    if name.startswith("data/") and name.endswith(".parquet"))
    if not shards:
        return
    try:
        import pyarrow.parquet as pq
        from huggingface_hub import hf_hub_download
    except ImportError:
        return
    counts: dict[str, int] = {}
    for shard in shards:
        try:
            path = retry(lambda s=shard: hf_hub_download(
                repo_id, s, repo_type="dataset"))
            split = shard.split("/")[1].split("-")[0]
            counts[split] = counts.get(split, 0) + int(
                pq.read_metadata(path).num_rows)
        except Exception:  # noqa: BLE001 - one bad shard skips
            continue
    if counts:
        ctx["dataset_meta"][repo_id]["splits"] = counts
        ctx["dataset_rows"][repo_id] = counts.get("train")


def hub_client():
    """Authenticated Hub client (HF_TOKEN from the environment)."""
    import os

    from huggingface_hub import HfApi

    return HfApi(token=os.environ.get("HF_TOKEN"))


def fetch_text(api, repo_id: str, filename: str, repo_type: str) -> str | None:
    """Download one small Hub file (None when absent)."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError

    try:
        path = retry(lambda: hf_hub_download(
            repo_id, filename, repo_type=repo_type))
    except EntryNotFoundError:
        return None
    return Path(path).read_text()


def push_readme(api, repo_id: str, repo_type: str, text: str) -> str:
    """Upload a README, returning ok, skipped or failed:<error>."""
    import tempfile

    try:
        existing = fetch_text(api, repo_id, "README.md", repo_type)
    except Exception as exc:  # noqa: BLE001 - network failure, reported
        return f"failed:readme-fetch:{exc}"
    if existing is not None and MARKER_BEGIN in existing:
        body_now = merge_card(existing, text)
        if body_now == existing:
            return "skipped:identical"
        text = body_now
    else:
        text = merge_card(existing, text)
    if repo_type == "dataset":
        # Never drop the auto dataset_info frontmatter the viewer needs.
        front, _old_body = split_frontmatter(existing or "")
        _new_front, new_body = split_frontmatter(text)
        if front:
            text = f"{front}\n{new_body}"
    with tempfile.NamedTemporaryFile(
            "w", suffix=".md", delete=False) as handle:
        handle.write(text)
        tmp = handle.name
    try:
        retry(lambda: api.upload_file(
            path_or_fileobj=tmp, path_in_repo="README.md",
            repo_id=repo_id, repo_type=repo_type,
            commit_message="Document runs: metrics, data pins, lineage (qc-cards)"))
    except Exception as exc:  # noqa: BLE001 - network failure, reported
        return f"failed:upload:{exc}"
    finally:
        Path(tmp).unlink(missing_ok=True)
    return "ok:replaced" if existing is None or existing_body_kind(existing) in (
        "stub", "empty") else "ok:merged"


def sync_collection(api, title: str, model_ids: list[str],
                    dataset_ids: list[str]) -> str:
    """Create (or reuse) one collection holding every carded repo."""
    collection = retry(lambda: api.create_collection(
        title,
        description="Finetuning-data language study: gsm8k x Indonesian "
        "regional languages x SFT/preference methods.",
        exists_ok=True))
    coll_slug = collection.slug
    for repo_id in sorted(model_ids):
        retry(lambda r=repo_id: api.add_collection_item(
            coll_slug, r, item_type="model", exists_ok=True))
    for repo_id in sorted(dataset_ids):
        retry(lambda r=repo_id: api.add_collection_item(
            coll_slug, r, item_type="dataset", exists_ok=True))
    return f"https://huggingface.co/collections/{coll_slug}"


def main(argv: list[str] | None = None) -> dict[str, Any]:
    """Generate cards locally; push and collect only with --push."""
    import argparse
    import json

    from dotenv import load_dotenv

    from src.utils.dataset_pins import load_pins

    load_dotenv(Path(__file__).resolve().parents[2] / ".env", override=False)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default="cards")
    parser.add_argument("--push", action="store_true")
    parser.add_argument("--collect", action="store_true",
                        help="sync the Hub collection after generation "
                        "(needs --push for fresh READMEs first)")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--models-only", action="store_true")
    parser.add_argument("--datasets-only", action="store_true")
    parser.add_argument("--collection-title",
                        default="Indonesian Low Resource Native Preference Tuning")
    args = parser.parse_args(argv)

    from src.utils.registry import load_series

    api = hub_client() if (args.push or args.collect) else None
    out = Path(args.out_dir)
    (out / "models").mkdir(parents=True, exist_ok=True)
    (out / "datasets").mkdir(parents=True, exist_ok=True)
    matrix_cells = load_matrix_cells()
    from pipeline.evals.run_cells import cell_log_dir

    matrix_dirs = {
        cell_log_dir("logs", cell["series"], cell)
        for cells in matrix_cells.values() for cell in cells}
    pins = load_pins()
    try:
        series_s01c = load_series("s01c_language_medium")
    except Exception:  # noqa: BLE001 - registry unavailable offline
        series_s01c = None
    ctx: dict[str, Any] = {
        "pins": pins, "matrix_cells": matrix_cells,
        "adapter_configs": {}, "dataset_rows": {},
        "dataset_meta": {}, "dev_evals": {},
        "series_s01c": series_s01c,
    }
    model_ids: list[str] = []
    dataset_ids: list[str] = []
    report_errors: list[str] = []
    if not args.datasets_only:
        if api is None:
            from huggingface_hub import HfApi as AnonApi

            list_api = AnonApi()
        else:
            list_api = api
        model_ids = sorted(
            m.id for m in list_api.list_models(author="sanggusti")
            if in_scope_repo(m.id, OTHER_PROJECT_MODEL_RES))
        if args.limit:
            model_ids = model_ids[:args.limit]
        train_datasets = {
            f"sanggusti/{c.get('benchmark')}-{c.get('train_language')}"
            f"{'-rft-pairs' if (c.get('backend') or 'sft') != 'sft' else '-rft'}"
            for cells in matrix_cells.values() for c in cells
            if c.get("benchmark") and c.get("train_language")}
        for repo_id in model_ids:
            parsed = parse_model_id(repo_id)
            if (parsed["benchmark"] and parsed["train_language"]
                    and parsed["method"] not in (None, "grpo")):
                suffix = ("-rft-pairs" if parsed["method"] not in ("sft",)
                          else "-rft")
                train_datasets.add(
                    f"sanggusti/{parsed['benchmark']}-"
                    f"{parsed['train_language']}{suffix}")
        for repo_id in sorted(train_datasets):
            try:
                info = retry(lambda r=repo_id: list_api.dataset_info(r))
                rows = splits_from_cardinfo(info)
                ctx["dataset_meta"][repo_id] = {"splits": rows}
                ctx["dataset_rows"][repo_id] = rows.get("train")
            except Exception:  # noqa: BLE001 - dataset may be renamed
                continue
        for repo_id in model_ids:
            text = None
            try:
                from huggingface_hub import hf_hub_download

                path = retry(lambda r=repo_id: hf_hub_download(
                    r, "adapter/adapter_config.json"))
                text = Path(path).read_text()
            except Exception:  # noqa: BLE001 - full finetune, no adapter
                pass
            ctx["adapter_configs"][repo_id] = (
                json.loads(text) if text else {})
        ctx["dev_evals"] = dev_eval_scan(matrix_dirs)
        for repo_id in model_ids:
            try:
                info = collect_model_info(repo_id, ctx)
                (out / "models" / (repo_id.replace("/", "__") + ".md")).write_text(
                    render_model_card(info))
            except Exception as exc:  # noqa: BLE001 - one bad repo skips
                report_errors.append(f"{repo_id}: {exc}")
    if not args.models_only:
        if api is None:
            from huggingface_hub import HfApi as AnonApi

            list_api = AnonApi()
        else:
            list_api = api
        dataset_ids = sorted(
            d.id for d in list_api.list_datasets(author="sanggusti")
            if in_scope_repo(d.id, OTHER_PROJECT_DATASET_RES))
        if args.limit:
            dataset_ids = dataset_ids[:args.limit]
        for repo_id in dataset_ids:
            if repo_id in ctx["dataset_meta"]:
                continue
            try:
                info = retry(lambda r=repo_id: list_api.dataset_info(r))
                rows = splits_from_cardinfo(info)
                ctx["dataset_meta"][repo_id] = {"splits": rows}
            except Exception:  # noqa: BLE001 - Hub hiccup, card notes it
                ctx["dataset_meta"][repo_id] = {"splits": {}}
            if not ctx["dataset_meta"][repo_id]["splits"]:
                backfill_dataset_counts(list_api, repo_id, ctx)
        for repo_id in dataset_ids:
            try:
                info = collect_dataset_info(repo_id, ctx)
                (out / "datasets" / (repo_id.replace("/", "__") + ".md")).write_text(
                    render_dataset_card(info))
            except Exception as exc:  # noqa: BLE001 - one bad repo skips
                report_errors.append(f"{repo_id}: {exc}")
    report: dict[str, Any] = {
        "models": model_ids, "datasets": dataset_ids,
        "out_dir": str(out), "push": {}, "collect_errors": report_errors,
    }
    if args.push and api is not None:
        for repo_id in model_ids:
            text = (out / "models" / (repo_id.replace("/", "__") + ".md")).read_text()
            report["push"][repo_id] = push_readme(api, repo_id, "model", text)
            print(f"{repo_id}: {report['push'][repo_id]}", flush=True)
        for repo_id in dataset_ids:
            text = (out / "datasets" / (repo_id.replace("/", "__") + ".md")).read_text()
            report["push"][repo_id] = push_readme(api, repo_id, "dataset", text)
            print(f"{repo_id}: {report['push'][repo_id]}", flush=True)
    if args.collect and api is not None:
        report["collection"] = sync_collection(
            api, args.collection_title, model_ids, dataset_ids)
        print(report["collection"], flush=True)
    (out / "report.json").write_text(json.dumps(report, indent=1))
    return report


if __name__ == "__main__":
    main()
