"""Validation figures and tables for the gsm8k -pro1 splits.

Answers what the contamination literature (GSM1k, Yao et al. 2024, MGSM-Pro)
demands of a re-instantiated control: coverage per language, freshness of the
new numbers, difficulty comparability (target magnitudes), the exclusion audit,
and the derivation diagram. Reads local manifests plus Hub base rows.

  uv run python -m pipeline.datagenerator.pro1_figures
  uv run python -m pipeline.datagenerator.pro1_figures --output-dir results/pro1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

from pipeline.datagenerator.derive_split import find_numbers  # noqa: E402
from src.analysis.inference import mde_paired  # noqa: E402
from src.analysis.report import render_markdown_table  # noqa: E402

plt.rcParams.update({
    "figure.dpi": 150,
    "font.size": 9,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.axisbelow": True,
})

LANGS = ["en", "id", "jv", "su", "min", "ace", "ban", "bjn", "bug"]
# Exclusion reasons grouped for figures; tables list every reason.
GROUPS = {
    "solved": ["solved"],
    "screen": ["number_words", "operator_words", "percent_coincidence", "repetition_encoding"],
    "parallel": ["digits_not_parallel"],
    "chain": [
        "no_annotation", "old_chain_broken", "chain_target_mismatch",
        "ambiguous", "degenerate", "sign_flip", "no_change", "collision",
    ],
}
REASONS = [reason for group in GROUPS.values() for reason in group]
COLORS = {
    "solved": "#2ca02c",
    "screen": "#ff7f0e",
    "parallel": "#d62728",
    "chain": "#9467bd",
}
GROUP_LABEL = {
    "solved": "solved",
    "screen": "question screen",
    "parallel": "digits not parallel",
    "chain": "chain unverifiable",
}
SEED = 47


def group_of(reason: str) -> str:
    """Figure group for a manifest reason."""
    for group, reasons in GROUPS.items():
        if reason in reasons:
            return group
    raise ValueError(f"unknown pro1 reason {reason!r}")


def parse_num(value: object) -> float | None:
    """Absolute float of a target literal, tolerating commas; None if unparsable."""
    try:
        return abs(float(str(value).replace(",", "")))
    except (ValueError, TypeError):
        return None


def changed_literals(mapping: dict[str, str]) -> int:
    """Count of literals the mapping actually changes."""
    return sum(1 for old, new in mapping.items() if old != new)


def load_manifests(manifest_dir: Path, benchmark: str) -> dict[str, list[dict]]:
    """Per-language manifests keyed by language code."""
    out = {}
    for lang in LANGS:
        path = manifest_dir / f"{benchmark}-{lang}-pro1-manifest.jsonl"
        with open(path, encoding="utf-8") as handle:
            out[lang] = [json.loads(line) for line in handle if line.strip()]
    return out


def load_base_rows(template: str, benchmark: str) -> dict[str, dict[str, dict]]:
    """Hub base test rows keyed by language then id."""
    from datasets import load_dataset

    rows: dict[str, dict[str, dict]] = {}
    for lang in LANGS:
        repo = template.format(benchmark=benchmark, language=lang)
        rows[lang] = {row["id"]: dict(row) for row in load_dataset(repo, split="test")}
    return rows


def coverage_counts(manifests: dict[str, list[dict]]) -> dict[str, Counter]:
    """Solved/exclusion counts per language."""
    counts = {}
    for lang, items in manifests.items():
        counter: Counter = Counter()
        for item in items:
            counter["solved" if item["solved"] else str(item.get("reason"))] += 1
        counts[lang] = counter
    return counts


def solved_overlap(manifests: dict[str, list[dict]]) -> dict[str, object]:
    """Cross-language solved-set agreement (the DiD sample alignment)."""
    solved = {
        lang: {item["id"] for item in items if item["solved"]}
        for lang, items in manifests.items()
    }
    union = set.union(*solved.values())
    pairs = [
        (len(solved[a] & solved[b]) / len(solved[a] | solved[b])
         if solved[a] | solved[b] else 1.0)
        for a, b in combinations(LANGS, 2)
    ]
    return {
        "intersection": len(set.intersection(*solved.values())),
        "union": len(union),
        "min_jaccard": min(pairs),
    }


def digit_lengths(text: str) -> list[int]:
    """Sorted digit-length multiset of a question's numeric literals."""
    return sorted(len(n.replace(",", "").replace(".", "")) for n in find_numbers(text))


def freshness_stats(
    manifests: dict[str, list[dict]],
    base: dict[str, dict[str, dict]],
    pro1: dict[str, dict[str, dict]],
) -> dict[str, object]:
    """Freshness and difficulty-comparability numbers on English solved items."""
    en_base, en_pro1 = base["en"], pro1["en"]
    changed, collisions, shifts = [], [], []
    length_changed = 0
    chain_lens: Counter = Counter()
    orig_targets, new_targets = [], []
    for item in manifests["en"]:
        if not item["solved"]:
            continue
        changed.append(changed_literals(item["mapping"]))
        original = str(en_base[item["id"]]["target"])
        if str(item["expected"]) == original:
            collisions.append(item["id"])
        old_num, new_num = parse_num(original), parse_num(item["expected"])
        if old_num is not None:
            orig_targets.append(old_num)
        if new_num is not None:
            new_targets.append(new_num)
        if old_num and new_num:
            shifts.append(math.log10(new_num) - math.log10(old_num))
        if digit_lengths(en_base[item["id"]]["question_en"]) != digit_lengths(
            en_pro1[item["id"]]["question"]
        ):
            length_changed += 1
        chain_lens[len(item["chain"])] += 1
    mean_shift = sum(shifts) / len(shifts)
    var_shift = sum((s - mean_shift) ** 2 for s in shifts) / (len(shifts) - 1)
    return {
        "n": len(changed),
        "changed_mean": sum(changed) / len(changed),
        "changed_min": min(changed),
        "changed_zero": sum(1 for c in changed if c == 0),
        "changed": changed,
        "collisions": collisions,
        "shift_mean": mean_shift,
        "shift_sd": math.sqrt(var_shift),
        "length_changed": length_changed,
        "chain_lens": dict(sorted(chain_lens.items())),
        "orig_targets": sorted(orig_targets),
        "new_targets": sorted(new_targets),
    }


def percentile(sorted_values: list[float], prob: float) -> float:
    """Nearest-rank percentile of a sorted list."""
    return sorted_values[int(prob * (len(sorted_values) - 1))]


def word_counter(manifests: dict[str, list[dict]]) -> dict[str, Counter]:
    """Trigger counts per word screen (English manifest)."""
    counters = {"number_words": Counter(), "operator_words": Counter()}
    for item in manifests["en"]:
        if item.get("reason") in counters:
            for word in item.get("words", []):
                counters[item["reason"]][word] += 1
    return counters


def exclusion_samples(
    manifests: dict[str, list[dict]], base: dict[str, dict[str, dict]]
) -> dict[str, object]:
    """Concrete audit rows: first example per exclusion reason."""
    samples: dict[str, object] = {}
    for item in manifests["en"]:
        reason = item.get("reason")
        if reason and reason != "digits_not_parallel" and reason not in samples:
            row = base["en"][item["id"]]
            samples[reason] = {
                "id": item["id"],
                "words": item.get("words"),
                "question": row["question_en"],
            }
    pairs = []
    for lang in LANGS[1:]:
        for item in manifests[lang]:
            if item.get("reason") == "digits_not_parallel":
                pairs.append({
                    "id": item["id"],
                    "language": lang,
                    "en": base["en"][item["id"]]["question_en"],
                    "lang": base[lang][item["id"]]["question"],
                })
                break
        if len(pairs) >= 3:
            break
    samples["digits_not_parallel"] = pairs
    return samples


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_coverage(counts: dict[str, Counter], path: Path) -> Path:
    """Stacked share of solved vs exclusion groups per language."""
    order = sorted(LANGS, key=lambda lang: -counts[lang]["solved"])
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    bottom = [0.0] * len(order)
    for group in GROUPS:
        values = [sum(counts[lang][reason] for reason in GROUPS[group]) for lang in order]
        ax.barh(order, values, left=bottom, color=COLORS[group], label=GROUP_LABEL[group])
        bottom = [b + v for b, v in zip(bottom, values, strict=True)]
    for i, lang in enumerate(order):
        ax.text(
            counts[lang]["solved"] / 2, i, str(counts[lang]["solved"]),
            va="center", ha="center", fontsize=8, color="white", fontweight="bold",
        )
    ax.set_xlabel("items (n = 1319 per language)")
    ax.set_title("pro1 perturbation coverage: solved vs excluded, by group")
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=8)
    return _save(fig, path)


def plot_freshness(stats: dict[str, object], path: Path) -> Path:
    """Histogram of changed literals per solved item (English)."""
    changed = stats["changed"]
    assert isinstance(changed, list)
    fig, ax = plt.subplots(figsize=(7, 3.8))
    lo, hi = min(changed), max(changed)
    ax.hist(changed, bins=range(lo, hi + 2), color="#1f77b4", edgecolor="white")
    ax.axvline(stats["changed_mean"], color="#d62728", linestyle="--", linewidth=1)
    ax.text(
        stats["changed_mean"], ax.get_ylim()[1] * 0.92,
        f"mean {stats['changed_mean']:.1f}", color="#d62728", fontsize=8, ha="left",
    )
    collisions = stats["collisions"]
    assert isinstance(collisions, list)
    ax.set_xlabel("distinct literals changed per item")
    ax.set_ylabel("items")
    ax.set_title(
        f"Freshness: every solved item changes (min {stats['changed_min']}, "
        f"zero-change {stats['changed_zero']}); target collisions {len(collisions)}/{stats['n']}"
    )
    return _save(fig, path)


def plot_magnitude(stats: dict[str, object], path: Path) -> Path:
    """Original vs re-instantiated target distributions (log scale)."""
    import numpy as np

    orig = [v for v in stats["orig_targets"] if v > 0]  # type: ignore[union-attr]
    new = [v for v in stats["new_targets"] if v > 0]  # type: ignore[union-attr]
    bins = np.logspace(
        math.log10(min(orig + new)), math.log10(max(orig + new)), 30
    )
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.hist(orig, bins=bins, histtype="step", linewidth=1.5,
            color="#1f77b4", label="original targets")
    ax.hist(new, bins=bins, histtype="step", linewidth=1.5,
            color="#d62728", label="re-instantiated targets")
    for values, color, height in ((orig, "#1f77b4", 0.88), (new, "#d62728", 0.68)):
        median = percentile(sorted(values), 0.5)
        ax.axvline(median, color=color, linestyle=":", linewidth=1)
        ax.text(median, ax.get_ylim()[1] * height, f"med {median:.0f}",
                color=color, fontsize=8, ha="center")
    ax.set_xscale("log")
    ax.set_xlabel("absolute target value (log scale)")
    ax.set_ylabel("items")
    ax.set_title(
        f"Difficulty comparability: log10 shift {stats['shift_mean']:+.2f} "
        f"(sd {stats['shift_sd']:.2f}); digit lengths preserved"
    )
    ax.legend(fontsize=8)
    return _save(fig, path)


def plot_words(counters: dict[str, Counter], path: Path, top: int = 8) -> Path:
    """Most frequent triggers of the number-word and operator screens."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.0), sharex=False)
    for ax, (reason, title) in zip(
        axes,
        [("number_words", "number words"), ("operator_words", "operator words")],
        strict=True,
    ):
        common = counters[reason].most_common(top)[::-1]
        words = [word for word, _ in common]
        values = [count for _, count in common]
        ax.barh(words, values, color="#ff7f0e")
        for word, value in zip(words, values, strict=True):
            ax.text(value + 2, word, str(value), va="center", fontsize=8)
        ax.set_xlabel("excluded items naming the word")
        ax.set_title(title)
    fig.suptitle("Word screens: top triggers (items can name several)")
    fig.tight_layout()
    return _save(fig, path)


def plot_diagram(counts: dict[str, Counter], path: Path) -> Path:
    """Derivation flow with English counts at each gate."""
    en = counts["en"]
    total = sum(en.values())
    main_x, exit_x = 0.32, 0.76
    screen = sum(en[reason] for reason in GROUPS["screen"])
    chain = sum(en[reason] for reason in GROUPS["chain"])
    boxes = [
        ("English test\n1319 items", main_x, 0.85, "#eef3ff"),
        ("word + shape\nscreens", main_x, 0.63, "#fff2e6"),
        ("digit-parallel\ncheck (per lang)", main_x, 0.43, "#fff2e6"),
        ("chain threading\n+ degeneracy", main_x, 0.23, "#eaf7ea"),
        (f"solved {en['solved']}\nperturbed + pushed", main_x, 0.05, "#2ca02c"),
    ]
    exits = [
        (f"passthrough {screen}\nwords kept", exit_x, 0.63, "#ff7f0e"),
        (f"passthrough {en['digits_not_parallel']}\n(en: 0 by def.)", exit_x, 0.43, "#d62728"),
        (f"passthrough {chain}\nunverifiable chain", exit_x, 0.23, "#9467bd"),
    ]
    fig, ax = plt.subplots(figsize=(7.5, 5.4))
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.12, 1)
    ax.axis("off")
    ax.set_title(f"pro1 derivation: one English mapping per item (seed {SEED}), "
                 f"conservative passthrough (n = {total})")
    assert total == 1319
    prev = None
    for text, x, y, color in boxes:
        box = FancyBboxPatch((x - 0.15, y - 0.055), 0.30, 0.11, boxstyle="round,pad=0.01",
                             facecolor=color, edgecolor="#333333")
        ax.add_patch(box)
        ax.text(x, y, text, ha="center", va="center", fontsize=8,
                color="white" if color == "#2ca02c" else "black")
        if prev is not None:
            ax.add_patch(FancyArrowPatch((x, prev - 0.055), (x, y + 0.055),
                                         arrowstyle="-|>", color="#333333",
                                         mutation_scale=12, linewidth=1))
        prev = y
    for (text, x, y, color), (_, _, gate_y, _) in zip(exits, boxes[1:4], strict=True):
        box = FancyBboxPatch((x - 0.13, y - 0.055), 0.26, 0.11, boxstyle="round,pad=0.01",
                             facecolor="white", edgecolor=color, linewidth=1.5)
        ax.add_patch(box)
        ax.text(x, y, text, ha="center", va="center", fontsize=7.5, color=color)
        ax.add_patch(FancyArrowPatch((main_x + 0.15, gate_y), (x - 0.13, y),
                                     arrowstyle="-|>", color=color,
                                     mutation_scale=12, linewidth=1))
    ax.text(0.5, -0.07, "Same mapping substitutes structurally into every translation; "
             "passthrough rows keep original text with pro1_solved=false.",
            ha="center", fontsize=7.5, style="italic")
    return _save(fig, path)


def coverage_table(counts: dict[str, Counter], overlap: dict[str, object]) -> str:
    """Markdown coverage tables plus alignment and power notes."""
    grouped = [
        {
            "language": lang,
            **{
                group: sum(counts[lang][reason] for reason in GROUPS[group])
                for group in GROUPS
            },
        }
        for lang in LANGS
    ]
    full = [
        {"language": lang, **{reason: counts[lang][reason] for reason in REASONS}}
        for lang in LANGS
    ]
    n = min(counts[lang]["solved"] for lang in LANGS)
    mde = ", ".join(f"q={q}: {mde_paired(q, n):.1f} pts" for q in (0.15, 0.2, 0.3))
    return "\n".join([
        "# pro1 coverage",
        "",
        "Solved vs excluded items per language (n = 1319 each), by group.",
        "",
        render_markdown_table(grouped, ["language"] + list(GROUPS)),
        "",
        "Full reason breakdown.",
        "",
        render_markdown_table(full, ["language"] + REASONS),
        "",
        f"Solved-set alignment across the 9 languages: intersection {overlap['intersection']}, "
        f"union {overlap['union']}, min pairwise Jaccard {overlap['min_jaccard']:.3f}.",
        f"Paired MDE at n = {n} (methodology 10.5): {mde}.",
        "",
    ])


def freshness_table(stats: dict[str, object]) -> str:
    """Markdown freshness and difficulty-comparability table."""
    orig = stats["orig_targets"]
    new = stats["new_targets"]
    assert isinstance(orig, list) and isinstance(new, list)
    rows = [
        {"metric": "solved items (en)", "value": stats["n"]},
        {"metric": "changed literals mean/min", "value": f"{stats['changed_mean']:.2f}/{stats['changed_min']}"},
        {"metric": "zero-change items", "value": stats["changed_zero"]},
        {"metric": "target collisions", "value": f"{len(stats['collisions'])}/{stats['n']} {stats['collisions']}"},  # type: ignore[arg-type]
        {"metric": "log10 magnitude shift mean (sd)",
         "value": f"{stats['shift_mean']:+.3f} ({stats['shift_sd']:.3f})"},
        {"metric": "digit-length multisets changed", "value": stats["length_changed"]},
        {"metric": "chain lengths", "value": stats["chain_lens"]},
        {"metric": "orig target p25/p50/p75",
         "value": "/".join(f"{percentile(orig, p):g}" for p in (0.25, 0.5, 0.75))},
        {"metric": "new target p25/p50/p75",
         "value": "/".join(f"{percentile(new, p):g}" for p in (0.25, 0.5, 0.75))},
    ]
    return "# pro1 freshness and difficulty comparability\n\n" + render_markdown_table(
        rows, ["metric", "value"]) + "\n"


REASON_NOTES = {
    "number_words": "a word such as 'three' would desynchronize from its perturbed digit twin.",
    "operator_words": "chain constants (half -> /2, twice -> *2) coincide with input values.",
    "percent_coincidence": "the /100 percent constant coincides with an input value of 100.",
    "repetition_encoding": "repeated addition encodes times-N with N in the question.",
    "digits_not_parallel": "spelled-out numbers or locale decimals break structural substitution.",
    "no_annotation": "no calculator annotation to re-execute.",
    "old_chain_broken": "the original chain does not evaluate.",
    "chain_target_mismatch": "unannotated algebra past the last annotation decides the target.",
    "ambiguous": "a chain literal matches zero or conflicting input/intermediate values.",
    "degenerate": "threaded values are mapping-invariant (the x/x trap).",
    "sign_flip": "re-execution flips an annotation sign (negative egg counts).",
    "no_change": "no literal varies.",
    "collision": "the recomputed target equals the original.",
}


def exclusions_table(samples: dict[str, object]) -> str:
    """Markdown audit surface: first example per exclusion reason."""
    lines = ["# pro1 exclusion audit", ""]
    for reason in REASONS:
        if reason == "solved" or reason not in samples:
            continue
        lines += ["## " + reason, "", REASON_NOTES[reason], ""]
        if reason == "digits_not_parallel":
            pairs = samples[reason]
            assert isinstance(pairs, list)
            for pair in pairs:
                lines += [
                    f"Item {pair['id']} ({pair['language']}):",
                    "",
                    f"> en: {pair['en']}",
                    "",
                    f"> {pair['language']}: {pair['lang']}",
                    "",
                ]
            continue
        sample = samples[reason]
        assert isinstance(sample, dict)
        words = f" naming {sample['words']}" if sample.get("words") else ""
        lines += [f"Item {sample['id']}{words}:", "", f"> {sample['question']}", ""]
    return "\n".join(lines)


def file_sha(path: Path) -> str:
    """Short SHA256 of a file for provenance."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        digest.update(handle.read())
    return digest.hexdigest()[:12]


def git_commit() -> str:
    """Current commit hash, or unknown outside a checkout."""
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def git_dirty(output_dir: Path) -> list[str]:
    """Tracked input paths with uncommitted changes (outputs excluded).

    Answers whether the generating code was dirty; files under output_dir
    always change during generation, so they are not counted.
    """
    try:
        out = subprocess.run(
            ["git", "status", "--porcelain"], capture_output=True, text=True, check=True
        ).stdout
    except (subprocess.CalledProcessError, FileNotFoundError):
        return ["unknown"]
    # No strip(): porcelain status codes live in the leading columns.
    prefix = str(output_dir).rstrip("/") + "/"
    return [
        line[3:] for line in out.splitlines()
        if line.strip() and not line[3:].startswith(prefix)
    ]


def hub_revisions(template: str, benchmark: str) -> dict[str, str]:
    """Hub commit SHA per base and pro1 repo."""
    from huggingface_hub import dataset_info

    revisions = {}
    for lang in LANGS:
        base_repo = template.format(benchmark=benchmark, language=lang)
        revisions[base_repo] = dataset_info(base_repo).sha
        revisions[f"{base_repo}-pro1"] = dataset_info(f"{base_repo}-pro1").sha
    return revisions


def main(argv: list[str] | None = None) -> dict[str, object]:
    """Build every pro1 table, figure, and provenance record."""
    parser = argparse.ArgumentParser(description="Validate the -pro1 splits with figures.")
    parser.add_argument("--manifest-dir", default="data/derived")
    parser.add_argument("--output-dir", default="results/pro1")
    parser.add_argument("--benchmark", default="gsm8k")
    parser.add_argument("--template", default="sanggusti/{benchmark}-{language}")
    args = parser.parse_args(argv)

    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env", override=False)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    manifests = load_manifests(Path(args.manifest_dir), args.benchmark)
    base = load_base_rows(args.template, args.benchmark)
    pro1_template = args.template + "-pro1"
    pro1 = load_base_rows(pro1_template, args.benchmark)

    counts = coverage_counts(manifests)
    overlap = solved_overlap(manifests)
    stats = freshness_stats(manifests, base, pro1)
    words = word_counter(manifests)
    samples = exclusion_samples(manifests, base)

    files: dict[str, str] = {}
    for name, writer in (
        ("coverage.md", lambda p: p.write_text(
            coverage_table(counts, overlap), encoding="utf-8")),
        ("freshness.md", lambda p: p.write_text(
            freshness_table(stats), encoding="utf-8")),
        ("exclusions.md", lambda p: p.write_text(
            exclusions_table(samples), encoding="utf-8")),
    ):
        target = out_dir / name
        writer(target)
        files[name] = file_sha(target)

    excluded = {
        lang: [item["id"] for item in items if not item["solved"]]
        for lang, items in manifests.items()
    }
    (out_dir / "excluded_ids.json").write_text(
        json.dumps(excluded, indent=2), encoding="utf-8")
    files["excluded_ids.json"] = file_sha(out_dir / "excluded_ids.json")

    for name, plot in (
        ("coverage.png", plot_coverage(counts, out_dir / "coverage.png")),
        ("freshness.png", plot_freshness(stats, out_dir / "freshness.png")),
        ("magnitude.png", plot_magnitude(stats, out_dir / "magnitude.png")),
        ("words.png", plot_words(words, out_dir / "words.png")),
        ("diagram.png", plot_diagram(counts, out_dir / "diagram.png")),
    ):
        files[name] = file_sha(plot)

    provenance = {
        "seed": SEED,
        "git_commit": git_commit(),
        "git_dirty": git_dirty(out_dir),
        "hub_revisions": hub_revisions(args.template, args.benchmark),
        "manifest_shas": {
            lang: file_sha(
                Path(args.manifest_dir) / f"{args.benchmark}-{lang}-pro1-manifest.jsonl")
            for lang in LANGS
        },
        "files": files,
    }
    (out_dir / "provenance.json").write_text(
        json.dumps(provenance, indent=2), encoding="utf-8")
    print(f"wrote {len(files) + 1} files to {out_dir}")
    return provenance


if __name__ == "__main__":
    main()
