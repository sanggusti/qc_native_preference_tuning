"""Translate GSM8K training solutions into tier-0 languages (approach A).

Context: the en r1 pilot proved bare-target SFT (question -> target number)
collapses gsm8k CoT (0.10 vs 0.797 base). Approach (A) trains
question -> full solution instead, which needs the 1,000 seeded GSM8K train
solutions translated into tier-0 languages (id, jv, su, min). Published
train splits carry only `target` plus `answer_en` (canonical schema,
methodology 5.3; gate.py notes translated completions were enforced at
translate time but never persisted), so the solutions must be translated now.

Translator recommendation: a Modal-served LLM over a vLLM OpenAI-compatible
endpoint (the pipeline/evals/serve_modal.py deploy + gate.openai_judge_fn
client pattern), NOT Adaption
and NOT NLLB-200 as the primary translator. Evidence, all on disk:
- Adaption is near-unusable: ~100 credits left, and the S01m amendment
  (docs/experiments.md section 4, 2026-12-05) already records that this
  cannot fund managed-loop work; 4,000 solutions are the same scale.
- NLLB-200 does cover min_Latn (configs/language/min.yaml carries
  flores_code min_Latn and nllb_supported true, as does every tier-0
  language), but as the primary solution translator it fails three ways:
  (1) no register control: methodology 4.2/5.2 pins ngoko/loma/standard
  via a register_instruction sentence substituted into the prompt, and
  NLLB takes only language codes; (2) sentence-trained:
  nllb_translate.py splits paragraphs because paragraph inputs lose
  trailing sentences, while solutions are multi-sentence texts whose ####
  line and <<lhs=result>> annotations must survive intact; (3)
  methodology reserves NLLB as the INDEPENDENT second opinion and
  back-translator (qe_chrf_nllb, qe_bt_*, the -rt bound), and a
  primary-NLLB choice destroys that independence.
- Cost: 4,000 solutions at ~500 tokens in/out each is ~2M input + ~2M
  output tokens; at 300 tok/s on L40S ($0.95/hr, configs/modal_rates.yaml)
  that is under 4 GPU-hours, about $4, inside the $200 cap with the
  budget check enforced before dispatch and measured spend recorded
  after. Throughput is unmeasured arithmetic, not conservative: prompts
  dispatch over a thread pool but the endpoint is manually deployed, so
  wall time is the burn risk to watch on the probe.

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

import re
import sys
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.datagenerator.derive_split import (  # noqa: E402
    eval_expression,
    literal_value,
    parse_annotations,
    repo_id,
    write_jsonl,
)
from pipeline.datagenerator.gate import extract_final_number  # noqa: E402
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
    "everywhere (1500, 2.5; never 1.500 or 2,5). Do not add, remove, or "
    "renumber any numbers (no added step numbering)."
)


def build_solution_blueprint(benchmark_entry: Any, language_entry: Any) -> str:
    """Item blueprint plus the solution-preservation notes for answers."""
    return build_blueprint(benchmark_entry, language_entry) + " " + SOLUTION_PRESERVE_NOTES


def render_solution_prompt(blueprint: str, solution_en: str) -> str:
    """Render one full translator prompt for a source solution."""
    return f"{blueprint}\n\n{SOLUTION_PROMPT_MARKER}\n{solution_en}"


_SIGNED_NUMBER = re.compile(r"-?\d+(?:[.,]\d+)*")
_PROSE_NUMBER = re.compile(r"-?\d+(?:[.,]\d+)*(?![A-Za-z])")


def canonical_numeral(literal: str) -> str:
    """Numeral for comparison: commas stripped, so 1,500 equals 1500.

    The prompt orders English formatting (1500, never 1.500 or 2,5), so a
    translator obeying it must not fail against comma-grouped source prose.
    """
    return literal.replace(",", "")


def strip_annotations(solution: str) -> str:
    """Solution prose with every <<lhs=result>> span removed."""
    return re.sub(r"<<.*?>>", "", solution)


def annotation_signed_literals(solution: str) -> list[str]:
    """Ordered signed digit literals inside <<lhs=result>> annotations.

    Whitespace is stripped first so "10-15" and "10 - 15" parse
    identically. Used only as the fallback when the SOURCE side's math
    does not parse (an unparseable translation always fails as
    annotation_invalid, even when byte-identical); the primary rule is
    mathematical validity (issue #203).
    """
    literals: list[str] = []
    for lhs, result in parse_annotations(solution):
        squashed = [re.sub(r"\s+", "", part) for part in (lhs, result)]
        for part in squashed:
            literals.extend(canonical_numeral(m) for m in _SIGNED_NUMBER.findall(part))
    return literals


_ARITHMETIC_LHS = re.compile(r"[\d\s+\-*/().,]*\Z")
_ARITHMETIC_RESULT = re.compile(r"-?[\d\s.,]*\Z")


def valid_annotation_results(solution: str) -> list[float] | None:
    """Ordered annotation results if every annotation computes, else None.

    Each <<lhs=result>> must evaluate (commas stripped first) to its
    stated result; one unparseable or wrong annotation voids the list. The
    charset guards close Python-literal smuggling on both sides (0x10, 1e3,
    1_000), and malformed <<...>> spans that parse_annotations skips void
    it too.
    """
    if len(re.findall(r"<<.*?>>", solution)) != len(parse_annotations(solution)):
        return None
    values: list[float] = []
    for lhs, result in parse_annotations(solution):
        if not _ARITHMETIC_LHS.fullmatch(lhs):
            return None
        if not _ARITHMETIC_RESULT.fullmatch(result):
            return None
        try:
            computed = eval_expression(lhs.replace(",", ""))
        except (ValueError, SyntaxError, ZeroDivisionError, OverflowError):
            return None
        stated = literal_value(result)
        if stated is None or abs(computed - stated) > 1e-9 * max(1.0, abs(stated)):
            return None
        values.append(stated)
    return values


def is_subsequence(needles: list[float], haystack: list[float]) -> bool:
    """Ordered containment with tolerance (valid added steps are harmless)."""
    cursor = 0
    for needle in needles:
        found = False
        while cursor < len(haystack):
            if abs(haystack[cursor] - needle) <= 1e-9 * max(1.0, abs(needle)):
                found, cursor = True, cursor + 1
                break
            cursor += 1
        if not found:
            return False
    return True


def normalize_prose_numerals(text: str) -> str:
    """Normalize digit spellings so faithful rewordings compare equal.

    English digit ordinals ("6th") and Indonesian-style digit ordinals
    ("ke-6", "ka-6") both read as bare digits; clock times ("2pm") keep
    their digit, which the letter boundary would otherwise eat as a ghost;
    typo commas inside plain numbers ("14, 400") are glued, but never
    after a decimal ("5.00, 300" stays two quantities), and
    space-separated numbers ("12 5") are never merged; operator-adjacent
    spaces ("10 - 15") are squashed. Deliberately NOT mapped:
    ordinal/cardinal WORDS ("sixth",
    "fifteen") collide with adverbs, discourse markers, and time units
    ("First find", "5 seconds"), so word<->digit conversions stay human
    hand-fix cases.
    """
    text = re.sub(r"(\d+)(st|nd|rd|th)\b", r"\1", text, flags=re.IGNORECASE)
    text = re.sub(r"\b(ke|ka)-(\d+)", r"\2", text, flags=re.IGNORECASE)
    text = re.sub(r"(\d+)\s*([ap])\.?m\.?\b", r"\1", text, flags=re.IGNORECASE)
    text = re.sub(r"(?<![\d.])(\d+),\s+(\d{3})\b", r"\1,\2", text)
    return re.sub(r"\s*([+\-*/=])\s*", r"\1", text)


def prose_numeral_multiset(text: str) -> Counter:
    """Canonical prose numerals as a multiset (annotations stripped).

    Order is deliberately NOT compared: faithful translation reorders
    sentences (SOV drift: "bottle of vitamin D3" / "botol vitamin D3
    berisi"), and derivation order lives in the annotations, which keep
    their own ordered subsequence rule. Token multiset still catches
    dropped, added, and flipped quantities; the letter boundary still
    rejects 9for-Marco ghosts. The #### line is included so trailing junk
    ("#### 2 plus 999") cannot hide behind the target check.
    """
    prose = strip_annotations(text)
    return Counter(
        canonical_numeral(m) for m in _PROSE_NUMBER.findall(normalize_prose_numerals(prose))
    )


def verify_solution_structure(
    source_answer: str, translated_answer: str
) -> tuple[bool, list[str]]:
    """Mechanical preservation check: target, annotation math, prose digits.

    The #### target must match numerically; every translation annotation
    must compute to its stated result while covering the source results in
    order (valid added steps pass; reordered or dropped derivations fail);
    and the prose must carry the same multiset of canonical numerals
    (catches dropped, added, and flipped quantities; order intentionally
    ignored since faithful translation reorders sentences). Byte-exactness
    is required nowhere except the #### delimiter: the math must be right,
    not identically spelled.
    """
    failures: list[str] = []
    src_target = extract_final_number(source_answer)
    tgt_target = extract_final_number(translated_answer)
    if src_target is None:
        failures.append("source_has_no_target")
    elif "####" not in translated_answer:
        failures.append("delimiter_missing")
    elif tgt_target is None or tgt_target != src_target:
        failures.append("target_changed")
    src_values = valid_annotation_results(source_answer)
    tgt_values = valid_annotation_results(translated_answer)
    if tgt_values is None:
        failures.append("annotation_invalid")
    elif src_values is None:
        if annotation_signed_literals(translated_answer) != annotation_signed_literals(
            source_answer
        ):
            failures.append("annotation_changed")
    elif not is_subsequence(src_values, tgt_values):
        failures.append("annotation_missing")
    if prose_numeral_multiset(translated_answer) != prose_numeral_multiset(source_answer):
        failures.append("prose_digits_changed")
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


def validate_source_rows(rows: list[dict[str, str]]) -> None:
    """Upfront source checks (free): unique ids, every row has a #### target.

    Paid translation must never discover a malformed source it could have
    rejected before dispatch.
    """
    seen: set[str] = set()
    dupes: list[str] = []
    untargeted: list[str] = []
    for row in rows:
        if row["source_id"] in seen:
            dupes.append(row["source_id"])
        seen.add(row["source_id"])
        if extract_final_number(row["answer_en"]) is None:
            untargeted.append(row["source_id"])
    problems = []
    if dupes:
        problems.append(f"duplicate ids, e.g. {dupes[:5]}")
    if untargeted:
        problems.append(f"rows without #### target, e.g. {untargeted[:5]}")
    if problems:
        raise ValueError("invalid solution sources: " + "; ".join(problems))


def regen_note(reasons: list[str]) -> str:
    """Failure note appended to a regen prompt (translate_benchmark precedent)."""
    return (
        f"\n\nPrevious attempt failed ({', '.join(reasons)}); "
        "fix exactly that and keep everything else."
    )


def verify_batch(
    rows: list[dict[str, str]],
    texts: list[str],
    language: str,
    register: str,
    blueprint_hash_value: str,
    translator_version_value: str,
) -> tuple[list[dict[str, Any]], dict[str, list[str]], dict[str, str]]:
    """Verify one translated batch; returns (ok rows, failures, texts by id)."""
    verify_row_survival(len(texts), len(rows))
    sidecar: list[dict[str, Any]] = []
    failures: dict[str, list[str]] = {}
    by_id: dict[str, str] = {}
    for row, text in zip(rows, texts, strict=True):
        by_id[row["source_id"]] = text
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
    return sidecar, failures, by_id


def orchestrate(
    rows: list[dict[str, str]],
    blueprint: str,
    translate_fn: Callable[[list[str]], list[str]],
    translator_version_value: str,
    language: str,
    register: str,
    blueprint_hash_value: str,
    chunk_size: int = 50,
    partial_path: str | Path | None = None,
    seed: tuple[dict[str, Any], ...] = (),
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Translate solutions in chunks with regen-once per chunk; verify every row.

    Rows are [{source_id, answer_en}]. Each chunk translates, verifies, then
    regenerates its failures once with the failure note appended (the
    translate_benchmark regen precedent), and persists seed + verified rows
    to partial_path when set, so a crash loses at most one chunk and a rerun
    resumes past verified ids. Deliberately excluded rungs: no NLLB fallback
    (it would destroy QE independence) and no exclusion (train discipline:
    never trim); surviving failures fail the run loudly with ids. Row count
    discipline is fatal throughout.
    """
    if not rows:
        raise ValueError("refusing to translate zero rows (nothing would verify)")
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
    sidecar: list[dict[str, Any]] = []
    failures: dict[str, list[str]] = {}
    regens = 0
    for start in range(0, len(rows), chunk_size):
        chunk = rows[start : start + chunk_size]
        prompts = [render_solution_prompt(blueprint, row["answer_en"]) for row in chunk]
        ok_rows, chunk_failures, _ = verify_batch(
            chunk, translate_fn(prompts), language, register,
            blueprint_hash_value, translator_version_value,
        )
        if chunk_failures:
            retry_rows = [row for row in chunk if row["source_id"] in chunk_failures]
            retry_prompts = [
                render_solution_prompt(blueprint, row["answer_en"])
                + regen_note(chunk_failures[row["source_id"]])
                for row in retry_rows
            ]
            regens += len(retry_rows)
            retry_ok, retry_failures, _ = verify_batch(
                retry_rows, translate_fn(retry_prompts), language, register,
                blueprint_hash_value, translator_version_value,
            )
            ok_rows.extend(retry_ok)
            chunk_failures = retry_failures
        sidecar.extend(ok_rows)
        failures.update(chunk_failures)
        if partial_path is not None:
            write_jsonl_atomic([*seed, *sidecar], partial_path)
    report = {
        "n_rows": len(rows),
        "n_ok": len(sidecar),
        "n_regens": regens,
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
        if id_column not in row:
            raise KeyError(f"row lacks the id column {id_column!r}; got {sorted(row)}")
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


class TruncationError(ValueError):
    """A translation hit max_tokens twice (needs a bigger cap, not more tries)."""

    def __init__(self, message: str, finish_reason: str | None = None):
        super().__init__(message)
        self.finish_reason = finish_reason


def openai_translate_fn(
    model: str,
    base_url: str | None,
    max_tokens: int = 2048,
    temperature: float = 0.0,
    api_key: str = "EMPTY",
    timeout: float = 300.0,
    workers: int = 8,
    retries: int = 2,
    truncation_as_empty: bool = False,
) -> Callable[[list[str]], list[str]]:
    """Build a translate_fn over an OpenAI-compatible API (lazy import).

    Point base_url at a Modal vLLM endpoint (the project default: vLLM needs
    no vendor key, so api_key defaults to a dummy). A HuggingFace model id
    without a base_url fails fast instead of querying OpenAI for a model it
    does not serve. Independent prompts run over a thread pool with per-call
    retries; truncation gets exactly one retry (length flakes exist under
    load; real truncation fails deterministically twice). With
    truncation_as_empty, a length-truncated prompt yields "" (a mining
    miss) instead of raising; transport errors and non-length finishes
    (policy, refusal) always raise so an outage can never masquerade as
    zero coverage.
    """
    if base_url is None and "/" in model:
        raise ValueError(f"translate model {model!r} needs translate_base_url (deploy it on Modal first)")

    def once(client: Any, prompt: str) -> str:
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        choice = response.choices[0]
        if getattr(choice, "finish_reason", "stop") not in ("stop", None):
            raise TruncationError(
                f"translation truncated ({choice.finish_reason})",
                finish_reason=choice.finish_reason,
            )
        return choice.message.content or ""

    def translate(prompts: list[str]) -> list[str]:
        import concurrent.futures

        import openai

        client = openai.OpenAI(base_url=base_url, api_key=api_key, timeout=timeout)

        def attempt(prompt: str) -> str:
            last: Exception | None = None
            truncations = 0
            for _ in range(max(retries, 0) + 1):
                try:
                    return once(client, prompt)
                except TruncationError as trunc:
                    if trunc.finish_reason != "length":
                        raise  # policy/refusal finishes are never mining misses
                    truncations += 1
                    if truncations > 1 or retries < 1:
                        if truncation_as_empty:
                            return ""
                        raise
                    last = TruncationError("retrying one length finish", finish_reason="length")
                except Exception as exc:  # noqa: BLE001 - transient endpoint errors
                    last = exc
            if truncation_as_empty and isinstance(last, TruncationError):
                return ""  # retries exhausted on a length finish: a miss, not fatal
            raise last  # all tries transient; re-raise the most recent

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(attempt, prompts))

    return translate


def resolve_translator(
    translator: str,
    model: str,
    base_url: str | None,
    max_tokens: int,
    temperature: float,
    api_key: str,
    call_timeout: float,
    workers: int,
    retries: int,
    gpu: str,
    timeout: float,
    skip_budget_check: bool = False,
    truncation_as_empty: bool = False,
) -> tuple[Callable[[list[str]], list[str]], str]:
    """Resolve the translator seam plus its version stamp (budget-checked).

    Callers resolving several functions for one job (RFT temperatures)
    check once themselves and pass skip_budget_check for the rest.
    """
    if translator == "fake":
        return echo_translate_fn(), "fake/echo"
    if translator == "openai_compatible":
        if not skip_budget_check:
            from pipeline.modal_runner.budget import check_budget, estimate_usd, load_rates

            rates = load_rates()
            status = check_budget(rates, estimate_usd(rates, gpu, timeout))
            print(f"budget ok: ${status['remaining_usd']:.2f} remaining after the planned job")
        return (
            openai_translate_fn(
                model, base_url, max_tokens, temperature, api_key,
                call_timeout, workers, retries,
                truncation_as_empty=truncation_as_empty,
            ),
            f"modal-vllm/{model}",
        )
    raise ValueError(f"unknown translator {translator!r}; expected openai_compatible or fake")


def default_sidecar_repo(naming_template: str, benchmark: str, language: str) -> str:
    """Conventional sidecar repo: the series dataset template plus -solutions."""
    return repo_id(naming_template, benchmark, language) + "-solutions"


def push_sidecar(
    rows: list[dict[str, Any]],
    repo: str,
    overwrite: bool = False,
    exists_fn: Callable[[str], bool] | None = None,
) -> str:
    """Push sidecar rows as the train split of a Hub repo (clobber-guarded).

    Records the train pin: a finetune consuming an unpinned sidecar repo is
    unreproducible, whether or not evals read it.
    """
    from datasets import Dataset

    from src.utils.dataset_pins import record_live_pin

    exists = exists_fn
    if exists is None:
        from huggingface_hub import repo_exists

        def exists(candidate: str) -> bool:
            return repo_exists(candidate, repo_type="dataset")
    if exists(repo) and not overwrite:
        raise ValueError(f"Hub repo {repo} exists; pass overwrite=true to republish")
    Dataset.from_list(rows).push_to_hub(repo, split="train")
    print(f"pinned train {record_live_pin(repo, 'train')}")
    return f"https://huggingface.co/datasets/{repo}"


def print_preflight(
    benchmark: str,
    language: str,
    series: str,
    n_rows: int,
    max_rows: int | None,
    translator: str,
    model: str,
    input_source: str,
    est_usd: float,
    push_to_hub: str | None,
) -> None:
    """Print the AGENTS.md pre-flight checklist before the paid path."""
    print("Pre-flight: translate_solutions")
    print(f"  config: benchmark={benchmark} language={language} series={series}")
    print(f"  dataset verified: {n_rows} rows from {input_source}")
    print(f"  model verified: {model} ({translator})")
    print(f"  cost: ~${est_usd:.2f} est; smoke_max_rows={max_rows}")
    print(f"  persistence: push_to_hub={push_to_hub}")


def write_jsonl_atomic(rows: list[dict[str, Any]], path: str | Path) -> Path:
    """Write JSONL atomically (tmp + rename): a crash never corrupts resumption."""
    import json
    import os

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp, target)
    return target


def load_partial(path: str | Path) -> dict[str, dict[str, Any]]:
    """Verified sidecar rows from a previous partial run, by id."""
    import json

    target = Path(path)
    if not target.exists():
        return {}
    try:
        with open(target, encoding="utf-8") as handle:
            rows = [json.loads(line) for line in handle if line.strip()]
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"partial file {target} is corrupt ({exc}); delete it to restart clean"
        ) from exc
    loaded = {}
    for row in rows:
        if not isinstance(row, dict) or "id" not in row:
            raise ValueError(
                f"partial file {target} has a row without an id; delete it to restart clean"
            )
        loaded[str(row["id"])] = row
    return loaded


def check_partial_freshness(
    done: dict[str, dict[str, Any]],
    translator_version_value: str,
    blueprint_hash_value: str,
) -> None:
    """Refuse resuming partials from a different translator or blueprint."""
    for row_id, row in done.items():
        row_version = str(row.get("translator_version") or "").removesuffix("+manual")
        if row_version != translator_version_value or row.get(
            "blueprint_hash"
        ) != blueprint_hash_value:
            raise ValueError(
                f"partial row {row_id} is from {row.get('translator_version')}/"
                f"{row.get('blueprint_hash')}, not this run; delete the partial "
                "file or rerun with the original settings"
            )


def load_fixes(path: str | None) -> dict[str, str]:
    """Hand-corrected translations {id: answer} for deterministic residues."""
    import json

    if not path:
        return {}
    fixes = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                fixes[str(row["id"])] = str(row["answer"])
    return fixes


def apply_fixes(
    fixes: dict[str, str],
    sources_by_id: dict[str, str],
    language: str,
    register: str,
    blueprint_hash_value: str,
    translator_version_value: str,
) -> dict[str, dict[str, Any]]:
    """Verify hand fixes like machine output; stamp survivors +manual.

    Unknown ids and preservation failures raise: a fix file is held to
    the same contract as the translator, never a waiver around it.
    """
    fixed = {}
    for row_id, answer in fixes.items():
        if row_id not in sources_by_id:
            raise ValueError(f"fix for unknown id {row_id}; check the fixes file")
        ok, reasons = verify_solution_structure(sources_by_id[row_id], answer)
        if not ok:
            raise ValueError(f"fix for {row_id} fails preservation: {reasons}")
        fixed[row_id] = build_sidecar_row(
            row_id, sources_by_id[row_id], answer, language, register,
            blueprint_hash_value, translator_version_value + "+manual",
        )
    return fixed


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
        if cfg.input_split != "train":
            raise ValueError(f"sidecars are train-only; refusing input_split={cfg.input_split!r}")
        if cfg.input_jsonl:
            input_dataset = None
            input_source = str(cfg.input_jsonl)
        else:
            input_dataset = cfg.input_dataset or repo_id(
                series.naming["hf_dataset"], bench_name, lang_code
            )
            input_source = f"{input_dataset}@{cfg.input_split}"
        rows = load_input_rows(
            cfg.input_jsonl, input_dataset, cfg.input_split, cfg.text_column, cfg.id_column
        )
        validate_source_rows(rows)
        if cfg.max_rows is not None:
            rows = rows[: cfg.max_rows]
        out_path = sidecar_output_path(cfg.output_dir, bench_name, lang_code, cfg.max_rows)
        if cfg.max_rows is None:
            require_no_clobber(out_path, bool(cfg.overwrite))
        partial_path = out_path.with_name(out_path.stem + "-partial.jsonl")
        done = load_partial(partial_path)
        blueprint = build_solution_blueprint(benchmark, language)
        hash_value = blueprint_hash(blueprint)
        print(f"Blueprint sha {hash_value} for {bench_name}/{lang_code} solutions")
        translate_fn, version = resolve_translator(
            cfg.translator, cfg.translate_model, cfg.translate_base_url,
            cfg.translate_max_tokens, cfg.translate_temperature, cfg.translate_api_key,
            cfg.translate_call_timeout, cfg.translate_workers, cfg.translate_retries,
            cfg.gpu, cfg.timeout,
        )
        if done:
            check_partial_freshness(done, version, hash_value)
            print(f"resuming: {len(done)} verified rows already translated")
            rows = [row for row in rows if row["source_id"] not in done]
        fixes = load_fixes(cfg.fixes_jsonl)
        if fixes:
            sources_by_id = {row["source_id"]: row["answer_en"] for row in rows}
            sources_by_id.update(
                {row_id: row["answer_en"] for row_id, row in done.items()}
            )
            fixed = apply_fixes(
                fixes, sources_by_id, lang_code,
                language["translation_register"], hash_value, version,
            )
            print(f"applying {len(fixed)} hand fixes")
            done.update(fixed)
            rows = [row for row in rows if row["source_id"] not in fixed]
        # Genuinely-empty input must fall through to orchestrate([]) and
        # raise; only a fully-consumed resume assembles from partials.
        already_complete = not rows and bool(done)
        from pipeline.modal_runner.budget import estimate_usd, load_rates, record_spend

        rates = load_rates()
        est_usd = 0.0 if cfg.translator == "fake" else estimate_usd(rates, cfg.gpu, cfg.timeout)
        push_target = cfg.push_to_hub
        if push_target == "default":
            push_target = default_sidecar_repo(
                series.naming["hf_dataset"], bench_name, lang_code
            )
        print_preflight(
            bench_name, lang_code, series["series"], len(rows),
            cfg.max_rows, cfg.translator, cfg.translate_model, input_source,
            est_usd, push_target,
        )
        import time as _time

        started = _time.monotonic()
        try:
            if already_complete:
                print("all rows already translated; assembling from the partial file")
                sidecar, report = [], {
                    "n_rows": 0, "n_ok": 0, "n_regens": 0, "failures": {},
                    "translator_version": version, "blueprint_hash": hash_value,
                }
            else:
                sidecar, report = orchestrate(
                    rows, blueprint, translate_fn, version,
                    lang_code, language["translation_register"], hash_value,
                    chunk_size=int(cfg.translate_chunk_size),
                    partial_path=partial_path, seed=tuple(done.values()),
                )
        finally:
            if cfg.translator != "fake":
                record_spend(
                    rates, cfg.gpu, _time.monotonic() - started,
                    f"solutions-{bench_name}-{lang_code}", version,
                )
        if report["failures"]:
            sample = dict(list(report["failures"].items())[:5])
            raise ValueError(
                f"{len(report['failures'])}/{report['n_rows']} solutions failed "
                f"preservation {sample}; partials kept at {partial_path}, "
                "fix the translator and resume, never trim"
            )
        merged = [*done.values(), *sidecar]
        path = write_jsonl(merged, out_path)
        print(f"Wrote {len(merged)} rows to {path}")
        if push_target:
            print(f"Pushed to {push_sidecar(merged, push_target, bool(cfg.overwrite))}")
        maybe_log_wandb(
            series.naming["wandb_project"],
            f"datagen-{bench_name}-{lang_code}-solutions",
            [bench_name, lang_code, series["series"]],
            OmegaConf.to_container(cfg, resolve=True),
            {"n_rows": len(merged), "n_regens": report["n_regens"],
             "push_to_hub": push_target,
             "translator_version": version, "blueprint_hash": hash_value},
        )

    hydra_main_fn()


if __name__ == "__main__":
    main()
