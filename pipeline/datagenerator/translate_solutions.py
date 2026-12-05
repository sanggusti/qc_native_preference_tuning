"""Translate GSM8K training solutions into tier-0 languages (approach A).

Context: the en r1 pilot proved bare-target SFT (question -> target number)
collapses gsm8k CoT (0.10 vs 0.797 base). Approach (A) trains
question -> full solution instead, which needs the 1,000 seeded GSM8K train
solutions translated into tier-0 languages (id, jv, su, min). Published
train splits carry only `target` plus `answer_en` (canonical schema,
methodology 5.3; gate.py notes translated completions were enforced at
translate time but never persisted), so the solutions must be translated now.

Translator recommendation: a Modal-served LLM over a vLLM OpenAI-compatible
endpoint (the serve_modal.py + gate.openai_judge_fn pattern), NOT Adaption
and NOT NLLB-200 as the primary translator. Evidence, all on disk:
- Adaption is near-unusable: ~100 credits left, and the S01m amendment
  (docs/experiments.md section 4, 2026-12-05) already records that this
  cannot fund managed-loop work; 4,000 solutions are the same scale.
- NLLB-200 does cover min_Latn (configs/language/min.yaml carries
  flores_code min_Latn and nllb_supported true, as does every tier-0
  language), but as the primary solution translator it fails four ways:
  (1) no register control: methodology 4.2/5.2 pins ngoko/loma/standard
  via a register_instruction sentence substituted into the prompt, and
  NLLB takes only language codes; (2) sentence-trained:
  nllb_translate.py splits paragraphs because paragraph inputs lose
  trailing sentences, while solutions are multi-sentence texts whose ####
  line and <<lhs=result>> annotations must survive intact; (3) CC-BY-NC
  outputs (nllb_translate.py, methodology 5.6) would encumber training
  data; (4) methodology reserves NLLB as the INDEPENDENT second opinion
  and back-translator (qe_chrf_nllb, qe_bt_*, the -rt bound), and a
  primary-NLLB choice destroys that independence.
- Cost: 4,000 solutions at ~500 tokens in/out each is ~2M input + ~2M
  output tokens; at a conservative 300 tok/s on L40S ($0.95/hr,
  configs/modal_rates.yaml) that is under 4 GPU-hours, about $4, inside
  the $200 cap with the budget check enforced before dispatch.

Persistence recommendation: (b) a joined-by-id sidecar, NOT republishing
the train splits with a new `answer` column. The published
sanggusti/gsm8k-{lang} train splits are frozen artifacts already consumed
by the en r1 pilot; republishing rewrites history mid-series, mixes two
translators (Adaption questions, LLM solutions) under one
translator_version column, and risks clobbering consumed rows. The sidecar
(sanggusti/gsm8k-{lang}-solutions, split train, one row per id) is
additive-only: same ids, same row count, joined loudly at finetune time,
with its own translator_version and blueprint_hash provenance.

Pure cores are stub-tested with no network. The translate call is an
injectable `translate_fn(prompts) -> texts` seam (like gate's judge_fn),
so the translator choice above stays replaceable.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.datagenerator.derive_split import (  # noqa: E402
    find_numbers,
    parse_annotations,
    repo_id,
    write_jsonl,
)
from pipeline.datagenerator.translate_benchmark import (  # noqa: E402
    blueprint_hash,
    build_blueprint,
    maybe_log_wandb,
    require_no_clobber,
    verify_row_survival,
)

SOLUTION_PROMPT_MARKER = "Solution to translate:"

SOLUTION_PRESERVE_NOTES = (
    'Keep the "#### <number>" final-answer line byte-identical: the same '
    "delimiter and the same target number. Keep every calculator annotation "
    "<<expression=result>> byte-identical: never paraphrase, reorder, or "
    "relocalize the numbers inside them. Use English number formatting "
    "everywhere (1500, 2.5; never 1.500 or 2,5)."
)


def build_solution_blueprint(benchmark_entry: Any, language_entry: Any) -> str:
    """Item blueprint plus the solution-preservation notes for answers."""
    return build_blueprint(benchmark_entry, language_entry) + " " + SOLUTION_PRESERVE_NOTES


def render_solution_prompt(blueprint: str, solution_en: str) -> str:
    """Render one full translator prompt for a source solution."""
    return f"{blueprint}\n\n{SOLUTION_PROMPT_MARKER}\n{solution_en}"


def solution_target_literal(solution: str) -> str | None:
    """Raw target literal after #### (first token), else None."""
    if "####" not in solution:
        return None
    tail = solution.split("####", 1)[1].strip()
    return tail.split()[0] if tail else None


def annotation_digit_literals(solution: str) -> list[str]:
    """Ordered digit literals inside <<lhs=result>> annotations."""
    literals: list[str] = []
    for lhs, result in parse_annotations(solution):
        literals.extend(find_numbers(lhs))
        literals.extend(find_numbers(result))
    return literals


def verify_solution_structure(
    source_answer: str, translated_answer: str
) -> tuple[bool, list[str]]:
    """Mechanical preservation check: target, annotations, numerals.

    The #### target literal must be identical, every <<lhs=result>>
    annotation must keep identical digit literals in order (reuse of the
    derive_split number machinery: translators must not paraphrase
    numbers), and every source numeral must appear in the translation.
    """
    failures: list[str] = []
    src_target = solution_target_literal(source_answer)
    tgt_target = solution_target_literal(translated_answer)
    if src_target is None:
        failures.append("source_has_no_target")
    elif tgt_target is None:
        failures.append("delimiter_missing")
    elif tgt_target != src_target:
        failures.append("target_changed")
    if annotation_digit_literals(translated_answer) != annotation_digit_literals(source_answer):
        failures.append("annotation_changed")
    if any(number not in translated_answer for number in find_numbers(source_answer)):
        failures.append("numeral_missing")
    return (not failures, failures)


def build_sidecar_row(
    source_id: str,
    answer_en: str,
    answer_tgt: str,
    language: str,
    register: str,
    blueprint_hash_value: str,
    translator_version_value: str,
) -> dict[str, Any]:
    """One joined-by-id sidecar row (same id as the published train split)."""
    return {
        "id": source_id,
        "answer": answer_tgt,
        "answer_en": answer_en,
        "language": language,
        "register": register,
        "blueprint_hash": blueprint_hash_value,
        "translator_version": translator_version_value,
    }


def join_sidecar(
    train_rows: list[dict[str, Any]],
    solutions_by_id: dict[str, str],
    id_column: str = "id",
) -> list[dict[str, Any]]:
    """Attach sidecar solutions to train rows; loud on missing/unknown ids."""
    joined = []
    for row in train_rows:
        row_id = str(row[id_column])
        if row_id not in solutions_by_id:
            raise ValueError(f"no translated solution for id {row_id}; re-run, never trim")
        joined.append({**row, "answer": solutions_by_id[row_id]})
    known = {str(row[id_column]) for row in train_rows}
    extra = [row_id for row_id in solutions_by_id if row_id not in known]
    if extra:
        raise ValueError(f"translator returned {len(extra)} unknown ids, e.g. {extra[:5]}")
    return joined


def orchestrate(
    rows: list[dict[str, str]],
    blueprint: str,
    translate_fn: Callable[[list[str]], list[str]],
    translator_version_value: str,
    language: str,
    register: str,
    blueprint_hash_value: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Translate solutions via the injected seam; verify every row.

    Rows are [{source_id, answer_en}]. Row count discipline is fatal: the
    translator must return exactly one text per prompt, and every
    preservation failure is reported per id for the caller to refuse.
    """
    prompts = [render_solution_prompt(blueprint, row["answer_en"]) for row in rows]
    translated = translate_fn(prompts)
    verify_row_survival(len(translated), len(rows))
    sidecar: list[dict[str, Any]] = []
    failures: dict[str, list[str]] = {}
    for row, text in zip(rows, translated, strict=True):
        ok, reasons = verify_solution_structure(row["answer_en"], text)
        if not ok:
            failures[row["source_id"]] = reasons
            continue
        sidecar.append(
            build_sidecar_row(
                row["source_id"], row["answer_en"], text, language, register,
                blueprint_hash_value, translator_version_value,
            )
        )
    report = {
        "n_rows": len(rows),
        "n_ok": len(sidecar),
        "failures": failures,
        "translator_version": translator_version_value,
        "blueprint_hash": blueprint_hash_value,
    }
    return sidecar, report


def load_input_rows(
    input_jsonl: str | None,
    input_dataset: str | None,
    input_split: str,
    text_column: str = "answer_en",
    id_column: str = "id",
) -> list[dict[str, str]]:
    """Load [{source_id, answer_en}] from exactly one of JSONL or Hub."""
    if bool(input_jsonl) == bool(input_dataset):
        raise ValueError("set exactly one of input_jsonl or input_dataset")
    if input_jsonl:
        import json

        raw: list[dict[str, Any]] = []
        with open(input_jsonl, encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    raw.append(json.loads(line))
    else:
        from datasets import load_dataset

        raw = [dict(row) for row in load_dataset(str(input_dataset), split=input_split)]
    rows = []
    for row in raw:
        if text_column not in row:
            raise KeyError(f"row lacks the solution column {text_column!r}; got {sorted(row)}")
        rows.append({"source_id": str(row[id_column]), "answer_en": str(row[text_column])})
    return rows


def sidecar_output_path(
    output_dir: str | Path, bench_name: str, lang_code: str, max_rows: int | None
) -> Path:
    """Local sidecar path; capped probes get a -rows{N} suffix."""
    name = f"{bench_name}-{lang_code}-train-solutions"
    if max_rows is not None:
        name += f"-rows{max_rows}"
    return Path(output_dir) / f"{name}.jsonl"


def echo_translate_fn() -> Callable[[list[str]], list[str]]:
    """Test/smoke seam: returns the embedded source solution unchanged."""

    def translate(prompts: list[str]) -> list[str]:
        marker = SOLUTION_PROMPT_MARKER + "\n"
        return [prompt.split(marker, 1)[1] if marker in prompt else prompt for prompt in prompts]

    return translate


def openai_translate_fn(
    model: str, base_url: str | None, max_tokens: int = 2048
) -> Callable[[list[str]], list[str]]:
    """Build a translate_fn over an OpenAI-compatible API (lazy import).

    Point base_url at a Modal vLLM endpoint (the project default: no vendor
    keys needed). A HuggingFace model id without a base_url fails fast
    instead of querying OpenAI for a model it does not serve.
    """
    if base_url is None and "/" in model:
        raise ValueError(f"translate model {model!r} needs translate_base_url (deploy it on Modal first)")

    def translate(prompts: list[str]) -> list[str]:
        import openai

        client = openai.OpenAI(base_url=base_url) if base_url else openai.OpenAI()
        texts = []
        for prompt in prompts:
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=max_tokens,
            )
            texts.append(response.choices[0].message.content or "")
        return texts

    return translate


def resolve_translator(
    translator: str, model: str, base_url: str | None, max_tokens: int, gpu: str, timeout: float
) -> tuple[Callable[[list[str]], list[str]], str]:
    """Resolve the translator seam plus its version stamp (budget-checked)."""
    if translator == "fake":
        return echo_translate_fn(), "fake/echo"
    if translator == "openai_compatible":
        from pipeline.modal_runner.budget import check_budget, estimate_usd, load_rates

        rates = load_rates()
        status = check_budget(rates, estimate_usd(rates, gpu, timeout))
        print(f"budget ok: ${status['remaining_usd']:.2f} remaining after the planned job")
        return openai_translate_fn(model, base_url, max_tokens), f"modal-vllm/{model}"
    raise ValueError(f"unknown translator {translator!r}; expected openai_compatible or fake")


def push_sidecar(rows: list[dict[str, Any]], repo: str) -> str:
    """Push sidecar rows as the train split of a Hub repo.

    Train-only artifact: the eval pins file tracks test splits, so no pin
    update is needed here.
    """
    from datasets import Dataset

    Dataset.from_list(rows).push_to_hub(repo, split="train")
    return f"https://huggingface.co/datasets/{repo}"


def print_preflight(
    benchmark: str,
    language: str,
    series: str,
    n_rows: int,
    max_rows: int | None,
    translator: str,
    push_to_hub: str | None,
) -> None:
    """Print the AGENTS.md pre-flight checklist before the paid path."""
    print("Pre-flight: translate_solutions")
    print(f"  config: benchmark={benchmark} language={language} series={series}")
    print(f"  rows: {n_rows} smoke_max_rows={max_rows}")
    print(f"  translator: {translator}")
    print(f"  persistence: push_to_hub={push_to_hub}")


def main() -> None:
    """Hydra entry point (deferred imports keep hydra out of test collection)."""
    from hydra import main as hydra_main
    from omegaconf import DictConfig

    @hydra_main(
        version_base=None,
        config_path="../../configs/datagenerator",
        config_name="translate_solutions",
    )
    def hydra_main_fn(cfg: DictConfig) -> None:
        from dotenv import load_dotenv
        from omegaconf import OmegaConf

        from src.utils.registry import load_entry, load_series

        load_dotenv(PROJECT_ROOT / ".env", override=False)
        language = load_entry("language", cfg.language)
        benchmark = load_entry("benchmark", cfg.benchmark)
        series = load_series(cfg.series)
        bench_name, lang_code = benchmark["name"], language["code"]
        if cfg.input_jsonl:
            input_dataset = None
        else:
            input_dataset = cfg.input_dataset or repo_id(
                series.naming["hf_dataset"], bench_name, lang_code
            )
        rows = load_input_rows(
            cfg.input_jsonl, input_dataset, cfg.input_split, cfg.text_column, cfg.id_column
        )
        if cfg.max_rows is not None:
            rows = rows[: cfg.max_rows]
        else:
            require_no_clobber(
                sidecar_output_path(cfg.output_dir, bench_name, lang_code, None),
                bool(cfg.overwrite),
            )
        blueprint = build_solution_blueprint(benchmark, language)
        hash_value = blueprint_hash(blueprint)
        print(f"Blueprint sha {hash_value} for {bench_name}/{lang_code} solutions")
        translate_fn, version = resolve_translator(
            cfg.translator, cfg.translate_model, cfg.translate_base_url,
            cfg.translate_max_tokens, cfg.gpu, cfg.timeout,
        )
        print_preflight(
            bench_name, lang_code, series["series"], len(rows),
            cfg.max_rows, cfg.translator, cfg.push_to_hub,
        )
        sidecar, report = orchestrate(
            rows, blueprint, translate_fn, version,
            lang_code, language["translation_register"], hash_value,
        )
        if report["failures"]:
            sample = dict(list(report["failures"].items())[:5])
            raise ValueError(
                f"{len(report['failures'])}/{report['n_rows']} solutions failed "
                f"preservation {sample}; fix the translator, never trim"
            )
        path = write_jsonl(
            sidecar, sidecar_output_path(cfg.output_dir, bench_name, lang_code, cfg.max_rows)
        )
        print(f"Wrote {len(sidecar)} rows to {path}")
        if cfg.push_to_hub:
            print(f"Pushed to {push_sidecar(sidecar, cfg.push_to_hub)}")
        maybe_log_wandb(
            series.naming["wandb_project"],
            f"datagen-{bench_name}-{lang_code}-solutions",
            [bench_name, lang_code, series["series"]],
            OmegaConf.to_container(cfg, resolve=True),
            {"n_rows": len(sidecar), "push_to_hub": cfg.push_to_hub,
             "translator_version": version, "blueprint_hash": hash_value},
        )

    hydra_main_fn()


if __name__ == "__main__":
    main()
