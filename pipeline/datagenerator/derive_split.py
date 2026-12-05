"""Derived evaluation splits: -rt, -nllb, -pro1 (issue #53).

Pure, tested cores plus a Hydra entry. Repository names render from the
series naming template, never composed by hand.
"""

from __future__ import annotations

import ast
import json
import operator
import random
import re
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_WORD = re.compile(r"[A-Za-z]+")
_ANNOTATION = re.compile(r"<<(.+?)=(.+?)>>")

# English cardinal words that can stand in for a perturbable quantity. Ordinals
# (first/second) and operators (twice/half/quarter) are structural and excluded:
# perturbing the digit literals around them keeps the item consistent, while a
# word such as "three" would desynchronize from its perturbed digit twin.
EN_NUMBER_WORDS = frozenset(
    """
    zero one two three four five six seven eight nine ten eleven twelve thirteen
    fourteen fifteen sixteen seventeen eighteen nineteen twenty thirty forty fifty
    sixty seventy eighty ninety hundred hundreds thousand thousands million millions
    billion billions dozen dozens couple couples pair pairs percent percentage
    """.split()
)

# Operator words whose chain constants (half -> /2, twice -> *2) coincide with
# input values: value-matching cannot separate the structural occurrence from
# the input occurrence (the "2/2" trap), so these items are excluded.
OPERATOR_WORDS = frozenset(
    """
    half halves halved halving twice thrice double doubled doubles doubling
    triple tripled triples tripling quadruple quadrupled quarter quarters quartered
    """.split()
)
_SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def repo_id(naming_template: str, benchmark: str, language: str, suffix: str = "") -> str:
    """Render a dataset repo id from the series naming template plus suffix."""
    return naming_template.format(benchmark=benchmark, language=language, suffix="") + suffix


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Load JSONL rows from a local file."""
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_hf_rows(repo_id: str, split: str) -> list[dict[str, Any]]:
    """Load Hub rows as plain dicts."""
    from datasets import load_dataset

    return [dict(row) for row in load_dataset(repo_id, split=split)]


def build_rt_row(
    source_id: str,
    back_translated: str,
    target: Any,
    instruction_en: str,
    question_en: str,
    answer_en: str,
) -> dict[str, Any]:
    """Canonical English row for the -rt split (same id, original target)."""
    return {
        "id": source_id,
        "question": back_translated,
        "target": target,
        "instruction": instruction_en,
        "instruction_en": instruction_en,
        "question_en": question_en,
        "answer_en": answer_en,
        "language": "en",
        "register": "neutral",
        "variant": "rt",
    }


def build_nllb_row(
    source_id: str,
    translated: str,
    target: Any,
    instruction: str,
    instruction_en: str,
    question_en: str,
    answer_en: str,
    language: str,
    register: str,
) -> dict[str, Any]:
    """Canonical L row for the -nllb split (same id, original target)."""
    return {
        "id": source_id,
        "question": translated,
        "target": target,
        "instruction": instruction,
        "instruction_en": instruction_en,
        "question_en": question_en,
        "answer_en": answer_en,
        "language": language,
        "register": register,
        "variant": "nllb",
    }


def find_numbers(text: str) -> list[str]:
    """Numeric literals in English formatting, in order of appearance."""
    return _NUMBER.findall(text)


def number_words(text: str) -> list[str]:
    """English cardinal words in the text (conservative contamination screen)."""
    return [w for w in (t.lower() for t in _WORD.findall(text)) if w in EN_NUMBER_WORDS]


def operator_words(text: str) -> list[str]:
    """English operator words whose chain constants collide with inputs."""
    return [w for w in (t.lower() for t in _WORD.findall(text)) if w in OPERATOR_WORDS]


def digits_parallel(en_question: str, lang_question: str) -> bool:
    """True when both questions carry the same multiset of digit literals.

    A translator may spell a number out, digitize a word, or use a locale
    decimal mark; in any of those cases the English-derived mapping cannot
    substitute structurally into the translation.
    """
    from collections import Counter

    return Counter(find_numbers(en_question)) == Counter(find_numbers(lang_question))


def _perturb_int(digits: str, rng: random.Random) -> str:
    if len(digits) <= 1:
        return str(rng.randrange(10))
    return str(rng.randrange(1, 10)) + "".join(str(rng.randrange(10)) for _ in digits[1:])


def perturb_mapping(numbers: list[str], rng: random.Random) -> dict[str, str]:
    """Seeded digit-preserving perturbation per distinct literal.

    Thousands separators are dropped (plain English formatting); decimal
    places are preserved.
    """
    mapping = {}
    for literal in dict.fromkeys(numbers):
        if "." in literal or "," in literal:
            clean = literal.replace(",", "")
            head, dot, tail = clean.partition(".")
            new_head = _perturb_int(head, rng)
            new_tail = "".join(str(rng.randrange(10)) for _ in tail)
            mapping[literal] = f"{new_head}.{new_tail}" if dot else new_head
        else:
            mapping[literal] = _perturb_int(literal, rng)
    return mapping


def substitute_numbers(text: str, mapping: dict[str, str]) -> str:
    """Replace whole numeric literals left to right (longest match wins)."""
    if not mapping:
        return text

    def replace(match: re.Match[str]) -> str:
        return mapping.get(match.group(0), match.group(0))

    return _NUMBER.sub(replace, text)


def _safe_eval(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPS:
        return _SAFE_OPS[type(node.op)](_safe_eval(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPS:
        return _SAFE_OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    raise ValueError(f"unsupported expression element: {type(node).__name__}")


def eval_expression(expression: str) -> float:
    """Evaluate a substituted arithmetic expression with the safe grammar."""
    return _safe_eval(ast.parse(expression, mode="eval"))


def parse_annotations(solution: str) -> list[tuple[str, str]]:
    """Ordered (lhs, result) calculator annotations of a GSM8K solution."""
    return [(lhs.strip(), res.strip()) for lhs, res in _ANNOTATION.findall(solution)]


def literal_value(literal: str) -> float | None:
    """Float value of a numeric literal, tolerating thousands separators."""
    try:
        return float(literal.replace(",", ""))
    except ValueError:
        return None


def thread_core(
    answer: str, mapping: dict[str, str]
) -> tuple[str | None, str, list[tuple[str, str, float, float]]]:
    """Re-execute the annotation chain under a literal mapping (no validity).

    Each annotation literal is rewritten by VALUE: mapped values take the
    mapping image, prior results take their threaded value. A literal with
    zero or conflicting candidates aborts the item, as does an original
    chain that does not evaluate or determine the stated target. Validity
    (sign, freshness) is decided by the caller per mapping.
    """
    annotations = parse_annotations(answer)
    if not annotations:
        return None, "no_annotation", []
    # The chain must determine the target: solutions that continue past the
    # last annotation (unannotated algebra) cannot re-execute. The dress item
    # gsm8k-test-00682 threads <<140-20=120>> while the target is 80.
    stated = answer.split("####", 1)[-1].strip().split()
    stated_value = literal_value(stated[0]) if stated else None
    final_result = literal_value(annotations[-1][1])
    if (
        stated_value is None
        or final_result is None
        or abs(stated_value - final_result) > 1e-6 * max(1.0, abs(stated_value))
    ):
        return None, "chain_target_mismatch", []
    inputs: dict[float, set[str]] = {}
    for literal, image in mapping.items():
        value = literal_value(literal)
        if value is not None:
            inputs.setdefault(value, set()).add(image)
    threaded: dict[float, set[float]] = {}
    chain: list[tuple[str, str, float, float]] = []
    for lhs, result in annotations:
        try:
            old_value = eval_expression(lhs)
        except (ValueError, SyntaxError, ZeroDivisionError, OverflowError):
            return None, "old_chain_broken", []
        result_value = literal_value(result)
        if result_value is None or abs(old_value - result_value) > 1e-6 * max(1.0, abs(old_value)):
            return None, "old_chain_broken", []

        def rewrite(match: re.Match[str]) -> str:
            literal = match.group(0)
            value = literal_value(literal)
            candidates = set()
            if value in inputs:
                candidates.update(inputs[value])
            if value in threaded:
                candidates.update(format_answer(item) for item in threaded[value])
            if len(candidates) != 1:
                raise LookupError(literal)
            return next(iter(candidates))

        try:
            new_lhs = _NUMBER.sub(rewrite, lhs)
            new_value = eval_expression(new_lhs)
        except (LookupError, ValueError, SyntaxError, ZeroDivisionError, OverflowError):
            return None, "ambiguous", []
        threaded.setdefault(result_value, set()).add(new_value)
        chain.append((lhs, new_lhs, old_value, new_value))
    final_values = threaded.get(final_result) if final_result is not None else None
    if not final_values or len(final_values) != 1:
        return None, "ambiguous", []
    return format_answer(next(iter(final_values))), "ok", chain


def thread_annotations(
    answer: str, mapping: dict[str, str]
) -> tuple[str | None, str, list[tuple[str, str, float, float]]]:
    """Threaded target with sign and freshness validity for the real mapping.

    Aborts when the threaded target flips sign against the stated target
    (negative egg counts), when no literal varies, or when the target
    collides with the original (no freshness). Probe mappings must use
    thread_core directly: adversarial images flip signs by design.
    """
    expected, reason, chain = thread_core(answer, mapping)
    if expected is None:
        return None, reason, []
    for _, _, old_value, new_value in chain:
        if (old_value > 0 > new_value) or (old_value < 0 < new_value) or (
            old_value == 0 and new_value < 0
        ):
            return None, "sign_flip", []
    if all(image == literal for literal, image in mapping.items()):
        return None, "no_change", []
    stated = answer.split("####", 1)[-1].strip().split()
    stated_value = literal_value(stated[0]) if stated else 0.0
    new_final = literal_value(expected)
    assert new_final is not None
    if abs(new_final - stated_value) <= 1e-9 * max(1.0, abs(stated_value)):
        return None, "collision", []
    return expected, "ok", chain


def shift_mapping(literals: list[str], shift: int) -> dict[str, str]:
    """Deterministic digit-cycle mapping that differs on every literal.

    Used only for the degeneracy check: images are guaranteed distinct from
    the original and from each other across shifts, never natural-looking.
    """
    mapping = {}
    for literal in dict.fromkeys(literals):
        clean = literal.replace(",", "")
        head, dot, tail = clean.partition(".")
        first = str((int(head[0]) + shift - 1) % 9 + 1) if head else ""
        rest = "".join(
            ch if not ch.isdigit() else str((int(ch) + shift) % 10)
            for ch in (head[1:] + dot + tail)
        )
        mapping[literal] = first + rest
    return mapping


def annotations_degenerate(answer: str, mappings: list[dict[str, str]]) -> bool:
    """True when an annotation's threaded value is mapping-invariant.

    A value that never changes while its literals do (the x/x trap) proves
    the occurrences are not all inputs; the item cannot thread soundly.
    Probes run on the core: adversarial images flip signs by design, so
    validity checks would abort spuriously.
    """
    chains = []
    for mapping in mappings:
        _, reason, chain = thread_core(answer, mapping)
        if reason != "ok":
            return True
        chains.append([value for _, _, _, value in chain])
    return any(len({values[i] for values in chains}) == 1 for i in range(len(chains[0])))


def chain_visible_literals(question: str, answer: str) -> list[str]:
    """Question literals whose value appears in some annotation lhs.

    Only these vary: a quantity the chain never consumes is either a
    distractor (freezing it is harmless) or an implicit coefficient
    (perturbing it desynchronizes the item, as in gsm8k-test-00148 where
    the chain prices one ticket while the question counts seven).
    """
    chain_values = set()
    for lhs, _ in parse_annotations(answer):
        for literal in find_numbers(lhs):
            value = literal_value(literal)
            if value is not None:
                chain_values.add(value)
    return [
        literal
        for literal in find_numbers(question)
        if literal_value(literal) in chain_values
    ]


def percent_coincidence(question: str) -> bool:
    """True for N% questions that also carry the value 100.

    The /100 percent constant then coincides with an input value and
    value-matching rewrites it as an input (gsm8k-test-00187 threads
    616*8/616); without the coincidence the constant is unmatched and
    the item already aborts as ambiguous.
    """
    if not re.search(r"\d\s*%", question):
        return False
    return any(literal_value(lit) == 100.0 for lit in find_numbers(question))


def _top_level_operands(node: ast.AST) -> list[ast.AST]:
    """Flatten one + or - chain; anything else is a single operand."""
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
        return _top_level_operands(node.left) + _top_level_operands(node.right)
    return [node]


def repetition_encoding(question: str, answer: str) -> bool:
    """True when an annotation repeats one value N times with N in the question.

    gsm8k-test-00553 threads 70+70 as 97+97 because the per-guest count 2
    perturbs to 5 while the two-fold repetition still encodes times-two.
    Powers (a*a) are exempt: identical occurrences of one quantity re-thread
    consistently, and x/x collapses are already caught by degeneracy.
    """
    question_values = set()
    for literal in find_numbers(question):
        value = literal_value(literal)
        if value is not None:
            question_values.add(value)
    for lhs, _ in parse_annotations(answer):
        try:
            tree = ast.parse(lhs, mode="eval")
        except SyntaxError:
            continue
        operands = _top_level_operands(tree.body)
        if len(operands) < 2 or not isinstance(tree.body, ast.BinOp):
            continue
        if not isinstance(tree.body.op, (ast.Add, ast.Sub)):
            continue
        try:
            values = [_safe_eval(operand) for operand in operands]
        except (ValueError, ZeroDivisionError, OverflowError):
            continue
        counts: dict[float, int] = {}
        for value in values:
            counts[value] = counts.get(value, 0) + 1
        if any(count > 1 and float(count) in question_values for count in counts.values()):
            return True
    return False


def format_answer(value: float) -> str:
    """Format a recomputed answer: int when integral, else trimmed decimals."""
    if abs(value - round(value)) < 1e-9:
        return str(int(round(value)))
    return f"{value:.4f}".rstrip("0").rstrip(".")


def reinstantiate(
    question: str, answer: str, rng: random.Random
) -> tuple[str, str, dict[str, Any]]:
    """Perturb question literals and recompute the target by re-execution.

    Returns (new_question, new_answer, manifest). The mapping covers the
    chain-visible question literals only; the target comes from threading
    the solution's annotation chain, and a degeneracy check across
    constructed mappings rejects items whose threaded values do not actually
    vary. Anything unverifiable stays unperturbed with solved=false so
    analysis can filter it. The returned solution text is a mechanical
    substitution (provenance only, unconsumed): intermediate values in prose
    cannot re-thread, so only the question and the recomputed target are
    valid outputs.
    """
    numbers = chain_visible_literals(question, answer)
    mapping = perturb_mapping(numbers, rng)
    manifest: dict[str, Any] = {"numbers": numbers, "mapping": mapping}
    expected, reason, chain = thread_annotations(answer, mapping)
    if expected is None:
        manifest.update({"solved": False, "reason": reason, "chain": []})
        return question, answer, manifest
    probes = [mapping, shift_mapping(numbers, 1), shift_mapping(numbers, 2)]
    if annotations_degenerate(answer, probes):
        manifest.update({"solved": False, "reason": "degenerate", "chain": []})
        return question, answer, manifest
    new_question = substitute_numbers(question, mapping)
    new_solution = substitute_numbers(answer, mapping)
    if "####" in new_solution:
        head = new_solution.split("####", 1)[0]
        new_answer = f"{head}#### {expected}"
    else:
        new_answer = new_solution
    manifest.update({"solved": True, "reason": None, "expected": expected, "chain": chain})
    return new_question, new_answer, manifest


def propagate_pro1(
    rows_by_language: dict[str, dict[str, str]], seed: int
) -> tuple[dict[str, list[dict[str, str]]], dict[str, dict[str, Any]]]:
    """Apply one perturbation mapping per item across every language.

    Input maps language -> {"question": ..., "answer": ...} for a single item;
    the mapping derives from the English row and substitutes structurally into
    every language (numbers are preserved fields). Returns (rows, manifest).
    """
    rng = random.Random(seed)
    english = rows_by_language["en"]
    _, _, manifest = reinstantiate(english["question"], english["answer"], rng)
    mapping = manifest["mapping"]
    out: dict[str, list[dict[str, str]]] = {}
    for language, row in rows_by_language.items():
        if manifest["solved"]:
            new_question = substitute_numbers(row["question"], mapping)
            new_solution = substitute_numbers(row["answer"], mapping)
            head = new_solution.split("####", 1)[0]
            new_answer = f"{head}#### {manifest['expected']}" if "####" in new_solution else new_solution
        else:
            new_question, new_answer = row["question"], row["answer"]
        out[language] = [{"question": new_question, "answer": new_answer}]
    return out, manifest


def load_nllb_map(path: str | Path) -> dict[str, str]:
    """Map source_id -> translated_text from a #52 NLLB output JSONL."""
    return {row["source_id"]: row["translated_text"] for row in load_jsonl(path)}


def load_input_rows(
    input_jsonl: str | None, input_dataset: str | None, split: str
) -> list[dict[str, Any]]:
    """Input rows from local JSONL or the Hub (exactly one source)."""
    if bool(input_jsonl) == bool(input_dataset):
        raise ValueError("set exactly one of input_jsonl, input_dataset")
    if input_jsonl:
        return load_jsonl(input_jsonl)
    return load_hf_rows(str(input_dataset), split)


def build_pro1_split(
    en_rows: list[dict[str, Any]], lang_rows: list[dict[str, Any]], seed: int
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Re-instantiated test rows for one language plus the per-id manifest.

    The perturbation mapping derives from the English row; translated rows
    carry no full solution, so their question is substituted and their target
    is the recomputed English answer. An item is perturbed only when its
    English question has no cardinal number-words (a word such as "three"
    would desynchronize from its perturbed digit twin), no operator words
    (their chain constants collide with inputs), and the translation carries
    the same digit multiset (structural substitution). Anything else passes
    through unchanged with solved=false and a reason for analysis to filter;
    question_en/answer_en always keep the original provenance text.
    """
    by_id = {row["id"]: row for row in lang_rows}
    out: list[dict[str, Any]] = []
    manifest: dict[str, dict[str, Any]] = {}
    for en in en_rows:
        lang = by_id.get(en["id"])
        if lang is None:
            raise ValueError(f"language split lacks id {en['id']}")
        words = number_words(en["question_en"])
        op_words = operator_words(en["question_en"])
        if words:
            item_manifest: dict[str, Any] = {
                "numbers": [],
                "mapping": {},
                "solved": False,
                "reason": "number_words",
                "words": sorted(set(words)),
            }
            row = dict(lang)
        elif percent_coincidence(en["question_en"]):
            item_manifest = {
                "numbers": [],
                "mapping": {},
                "solved": False,
                "reason": "percent_coincidence",
            }
            row = dict(lang)
        elif repetition_encoding(en["question_en"], en["answer_en"]):
            item_manifest = {
                "numbers": [],
                "mapping": {},
                "solved": False,
                "reason": "repetition_encoding",
            }
            row = dict(lang)
        elif op_words:
            item_manifest = {
                "numbers": [],
                "mapping": {},
                "solved": False,
                "reason": "operator_words",
                "words": sorted(set(op_words)),
            }
            row = dict(lang)
        elif not digits_parallel(en["question_en"], lang["question"]):
            item_manifest = {
                "numbers": [],
                "mapping": {},
                "solved": False,
                "reason": "digits_not_parallel",
            }
            row = dict(lang)
        else:
            rows, item_manifest = propagate_pro1(
                {
                    "en": {"question": en["question_en"], "answer": en["answer_en"]},
                    "lang": {"question": lang["question"], "answer": ""},
                },
                seed,
            )
            row = dict(lang)
            row["question"] = rows["lang"][0]["question"]
            if item_manifest["solved"]:
                row["target"] = item_manifest["expected"]
            elif "reason" not in item_manifest or item_manifest["reason"] is None:
                item_manifest["reason"] = "ambiguous"
        row["variant"] = "pro1"
        row["pro1_solved"] = item_manifest["solved"]
        out.append(row)
        manifest[str(en["id"])] = item_manifest
    return out, manifest


def write_jsonl(rows: list[dict[str, Any]], path: str | Path) -> Path:
    """Persist rows locally (Hub storage is not the only copy)."""
    import json

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return target


def push_test_split(
    rows: list[dict[str, Any]], repo: str, private: bool
) -> str:
    """Push rows as the test split of a Hub repo."""
    from datasets import Dataset

    if private:
        from huggingface_hub import create_repo

        create_repo(repo, private=True, exist_ok=True)
    Dataset.from_list(rows).push_to_hub(repo, split="test")
    return f"https://huggingface.co/datasets/{repo}"


def derive_rt_nllb(
    input_rows: list[dict[str, Any]],
    nllb_map: dict[str, str],
    variant: str,
    language: str,
    register: str,
) -> list[dict[str, Any]]:
    """Join NLLB outputs onto input rows (rt reads English back-translations).

    rt rows carry rt_chrf, the chrF++ of the back-translation against the
    original English: low-resource back-translations degenerate into
    Bible-text hallucination (ace), so analysis filters rt_chrf >= 30.
    """
    build = build_rt_row if variant == "rt" else build_nllb_row
    out = []
    for row in input_rows:
        if row["id"] not in nllb_map:
            raise ValueError(f"no NLLB output for id {row['id']}")
        if variant == "rt":
            from pipeline.covariates.similarity import chrf_plusplus

            rt_row = build(
                row["id"],
                nllb_map[row["id"]],
                row["target"],
                row["instruction_en"],
                row["question_en"],
                row["answer_en"],
            )
            rt_row["rt_chrf"] = round(
                chrf_plusplus(nllb_map[row["id"]], row["question_en"]), 1
            )
            out.append(rt_row)
        else:
            out.append(
                build(
                    row["id"],
                    nllb_map[row["id"]],
                    row["target"],
                    row["instruction"],
                    row["instruction_en"],
                    row["question_en"],
                    row["answer_en"],
                    language,
                    register,
                )
            )
    return out


def main() -> None:

    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env", override=False)
    """Hydra entry point (deferred imports keep hydra out of test collection)."""
    from hydra import main as hydra_main
    from omegaconf import DictConfig

    @hydra_main(version_base=None, config_path="../../configs", config_name="derive_split")
    def hydra_main_fn(cfg: DictConfig) -> None:
        bench_name, lang_code = cfg.benchmark.name, cfg.language.code
        variant = cfg.variant
        if variant == "pro1" and bench_name != "gsm8k":
            raise ValueError("pro1 is defined for gsm8k only")
        target = cfg.push_to_hub or (
            repo_id(cfg.series.naming["hf_dataset"], bench_name, lang_code) + f"-{variant}"
        )
        if variant == "pro1":
            if cfg.test_source == "hub":
                template = cfg.series.naming["hf_dataset"]
                en_rows = load_hf_rows(
                    repo_id(template, bench_name, "en"), cfg.input_split
                )
                lang_rows = load_hf_rows(
                    repo_id(template, bench_name, lang_code), cfg.input_split
                )
            else:
                local = Path(cfg.test_source)
                en_rows = load_jsonl(local / f"{bench_name}-en-{cfg.input_split}.jsonl")
                lang_rows = load_jsonl(
                    local / f"{bench_name}-{lang_code}-{cfg.input_split}.jsonl"
                )
            rows, manifest = build_pro1_split(en_rows, lang_rows, int(cfg.seed))
            manifest_path = write_jsonl(
                [{"id": key, **value} for key, value in manifest.items()],
                Path(cfg.output_dir) / f"{bench_name}-{lang_code}-pro1-manifest.jsonl",
            )
            print(f"manifest: {manifest_path}")
        else:
            if not cfg.nllb_jsonl:
                raise ValueError(f"variant {variant} needs nllb_jsonl (issue #52 output)")
            input_rows = load_input_rows(cfg.input_jsonl, cfg.input_dataset, cfg.input_split)
            rows = derive_rt_nllb(
                input_rows,
                load_nllb_map(cfg.nllb_jsonl),
                variant,
                lang_code,
                cfg.language.get("register_instruction", ""),
            )
        if cfg.max_rows is not None:
            rows = rows[: int(cfg.max_rows)]
        local_path = write_jsonl(
            rows, Path(cfg.output_dir) / f"{bench_name}-{lang_code}-{variant}.jsonl"
        )
        print(f"wrote {len(rows)} rows to {local_path}")
        if cfg.max_rows is not None:
            print("smoke cap set; skipping Hub push")
            return
        print(f"pushed to {push_test_split(rows, target, bool(cfg.private))}")
        from src.utils.dataset_pins import record_live_pin

        print(f"pinned test {record_live_pin(target, 'test')} (issue #180)")

    hydra_main_fn()


if __name__ == "__main__":
    main()
