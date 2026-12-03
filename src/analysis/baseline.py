"""Baseline figure composer: B(L) panels, scorer gap, discordance, fidelity, floor.

Pure assembly over per-sample tidy rows (the export.json schema); the runner
in pipeline/evals/baseline_report.py loads sweep logs and writes versioned
artifacts. Conventions: facet by benchmark, languages in series order
(exposure-ordered, never alphabetical), CI on every estimate, paired methods
on shared source_ids.
"""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.analysis import inference as inf
from src.analysis import report as rep
from src.analysis.logs import to_correct


def _save(fig_path: str | Path) -> Path:
    out = Path(fig_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    return out


def score_values(samples: list[dict[str, Any]], scorer: str) -> list[float]:
    """Per-sample 1.0/0.0 under one scorer (unscorable rows dropped)."""
    values = []
    for sample in samples:
        value = to_correct((sample.get("scores") or {}).get(scorer))
        if value is not None:
            values.append(value)
    return values


def primary_scorer(samples: list[dict[str, Any]]) -> str:
    """Locale-tolerant numeric match, else choice, else the first scorer."""
    names: list[str] = []
    for sample in samples:
        for name in (sample.get("scores") or {}):
            if name not in names:
                names.append(name)
    for preferred in ("numeric_match_locale", "choice"):
        if preferred in names:
            return preferred
    if not names:
        raise ValueError("cell has no scorer outputs")
    return names[0]


def cell_summary(
    values: list[float], n_draws: int = 10000, seed: int = 47
) -> dict[str, float]:
    """Estimate with item-bootstrap and Wilson intervals."""
    boot = inf.item_bootstrap(values, n_draws=n_draws, seed=seed)
    lo_w, hi_w = inf.wilson_interval(round(sum(values)), len(values))
    return {
        "n": float(len(values)),
        "accuracy": boot["estimate"],
        "lo95": boot["lo"],
        "hi95": boot["hi"],
        "wilson_lo": lo_w,
        "wilson_hi": hi_w,
    }


def baseline_table(
    cells: dict[tuple[str, str], list[dict[str, Any]]],
    n_draws: int = 10000,
    seed: int = 47,
) -> list[dict[str, Any]]:
    """One row per (benchmark, language) under the primary scorer."""
    rows = []
    for (benchmark, language), samples in sorted(cells.items()):
        scorer = primary_scorer(samples)
        summary = cell_summary(score_values(samples, scorer), n_draws, seed)
        rows.append({
            "benchmark": benchmark, "language": language, "scorer": scorer,
            "n": int(summary["n"]), "accuracy": round(summary["accuracy"], 4),
            "lo95": round(summary["lo95"], 4), "hi95": round(summary["hi95"], 4),
            "wilson_lo": round(summary["wilson_lo"], 4),
            "wilson_hi": round(summary["wilson_hi"], 4),
        })
    return rows


_LINE_STYLES = (
    ("chance", {"color": "#999999", "linestyle": ":"}),
    ("floor", {"color": "#2ca02c", "linestyle": "--"}),
    ("ceiling", {"color": "#d62728", "linestyle": "--"}),
)
_LINE_FALLBACK = {"color": "#1f77b4", "linestyle": "--"}


def _line_style(name: str) -> dict[str, str]:
    for keyword, style in _LINE_STYLES:
        if keyword in name:
            return style
    return _LINE_FALLBACK


def dot_interval_plot(
    labels: list[str],
    estimates: list[float],
    lower: list[float],
    upper: list[float],
    path: str | Path,
    title: str = "Baseline accuracy with 95% intervals",
    reference_lines: dict[str, float] | None = None,
    groups: list[str] | None = None,
) -> Path:
    """Dot-interval panel: first label on top, tier-colored points.

    Reference lines carry distinct styles with direct labels (no legend
    lookups); point groups get one legend entry each.
    """
    positions = list(range(len(labels)))
    _, ax = plt.subplots(figsize=(6.5, max(2.5, 0.55 * len(labels) + 1)))

    series = sorted(set(groups)) if groups else [None]
    palette = {name: f"C{i}" for i, name in enumerate(series)}
    for name in series:
        idx = [i for i, g in enumerate(groups or [None] * len(labels)) if g == name]
        ax.errorbar(
            [estimates[i] for i in idx], [positions[i] for i in idx],
            xerr=[[estimates[i] - lower[i] for i in idx],
                  [upper[i] - estimates[i] for i in idx]],
            fmt="o", capsize=3, color=palette[name] if groups else "black",
            ecolor="#444444", label=name,
        )
    for name, value in (reference_lines or {}).items():
        style = _line_style(name)
        ax.axvline(value, linewidth=1, **style)
        ax.text(value, 0.97, f" {name} {value:g}",
                transform=ax.get_xaxis_transform(), rotation=90,
                va="top", ha="left", fontsize=8, color=style["color"])
    ax.set_yticks(positions)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("accuracy")
    ax.set_xlim(0, 1)
    ax.set_title(title)
    if groups:
        ax.legend(loc="lower right", fontsize=8)
    return _save(path)


def scorer_gap(
    samples: list[dict[str, Any]],
    strict: str = "match",
    tolerant: str = "numeric_match_locale",
    n_draws: int = 10000,
    seed: int = 47,
) -> dict[str, float] | None:
    """Paired tolerant-minus-strict gap with an item-bootstrap interval."""
    pairs = [
        (to_correct(s.get("scores", {}).get(strict)), to_correct(s.get("scores", {}).get(tolerant)))
        for s in samples
    ]
    diffs = [b - a for a, b in pairs if a is not None and b is not None]
    if not diffs:
        return None
    boot = inf.item_bootstrap(diffs, n_draws=n_draws, seed=seed)
    disc = sum(1 for d in diffs if d != 0)
    return {"estimate": boot["estimate"], "lo95": boot["lo"], "hi95": boot["hi"],
            "n": float(len(diffs)), "discordant": float(disc)}


def paired_values(
    left: list[dict[str, Any]], right: list[dict[str, Any]], scorer: str
) -> tuple[list[float], list[float]]:
    """Paired per-sample values on shared source_ids, in left order."""
    by_id = {}
    for sample in right:
        value = to_correct((sample.get("scores") or {}).get(scorer))
        if value is not None and sample.get("source_id") is not None:
            by_id[str(sample["source_id"])] = value
    paired = []
    for sample in left:
        a = to_correct((sample.get("scores") or {}).get(scorer))
        b = by_id.get(str(sample.get("source_id")))
        if a is not None and b is not None:
            paired.append((a, b))
    return [a for a, _ in paired], [b for _, b in paired]


def discordance_pair(
    left: list[float], right: list[float], n_items: int, seed: int = 47
) -> dict[str, float]:
    """Discordance rate, McNemar p, and paired MDE inputs for one pair."""
    discord = [1.0 if a != b else 0.0 for a, b in zip(left, right, strict=True)]
    b = sum(1 for a, c in zip(left, right, strict=True) if a == 1 and c == 0)
    c = sum(1 for a, d in zip(left, right, strict=True) if a == 0 and d == 1)
    q = sum(discord) / len(discord) if discord else 0.0
    return {
        "n_shared": float(len(discord)),
        "discordance": q,
        "mcnemar_p": inf.mcnemar_exact(b, c),
        "mde_paired": inf.mde_paired(q, n_items),
    }


def fidelity_shares(samples: list[dict[str, Any]]) -> dict[str, float]:
    """Share of responses per output-language label."""
    labels = [s.get("lid_label", "unlabeled") for s in samples]
    return {label: labels.count(label) / len(labels) for label in sorted(set(labels))} if labels else {}


def grouped_fidelity(
    shares: dict[str, float], target_code: str, pivot_code: str = "ind_Latn"
) -> dict[str, float]:
    """Collapse labels to target / Indonesian-pivot / other shares.

    Whole-item top-1 GlotLID undercounts mixed text (methodology section 6:
    Javanese-dominant responses with Indonesian mixing vote ind_Latn), so the
    reportable verdict is the three-way split, not the raw 70-label tail.
    """
    grouped = {"target": 0.0, pivot_code: 0.0, "other": 0.0}
    for label, share in shares.items():
        if label == target_code:
            grouped["target"] += share
        elif label == pivot_code:
            grouped[pivot_code] += share
        else:
            grouped["other"] += share
    if target_code == pivot_code:
        grouped = {"target": grouped["target"], "other": grouped["other"]}
    return grouped


def stacked_share_plot(
    labels: list[str],
    shares: list[dict[str, float]],
    path: str | Path,
    title: str = "Output-language fidelity per eval language",
) -> Path:
    """Horizontal stacked bars of response-language shares per language."""
    categories = sorted({key for row in shares for key in row})
    _, ax = plt.subplots(figsize=(7, max(2.5, 0.55 * len(labels) + 1)))
    lefts = [0.0] * len(labels)
    for category in categories:
        widths = [row.get(category, 0.0) for row in shares]
        ax.barh(labels, widths, left=lefts, label=category)
        lefts = [old + new for old, new in zip(lefts, widths, strict=True)]
    ax.set_xlabel("share of responses")
    ax.set_xlim(0, 1)
    ax.invert_yaxis()
    ax.set_title(title)
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=8)
    return _save(path)


def floor_verdicts(
    summaries: dict[str, dict[str, float]],
    floor: dict[str, float],
    ceiling_en: float,
) -> list[dict[str, Any]]:
    """Floor/ceiling verdicts from Wilson intervals (Phase 2 selection input)."""
    rows = []
    for language, threshold in sorted(floor.items()):
        summary = summaries.get(language)
        if summary is None:
            rows.append({"language": language, "rule": f"floor {threshold:g}", "verdict": "missing"})
            continue
        lo, hi = summary["wilson_lo"], summary["wilson_hi"]
        verdict = "clears" if lo >= threshold else ("fails" if hi < threshold else "undetermined")
        rows.append({"language": language, "rule": f"floor {threshold:g}",
                     "accuracy": round(summary["accuracy"], 4),
                     "wilson": f"[{lo:.3f}, {hi:.3f}]", "verdict": verdict})
    en = summaries.get("en")
    if en is not None:
        verdict = "headroom" if en["wilson_hi"] < ceiling_en else "ceiling-risk"
        rows.append({"language": "en", "rule": f"ceiling {ceiling_en:g}",
                     "accuracy": round(en["accuracy"], 4),
                     "wilson": f"[{en['wilson_lo']:.3f}, {en['wilson_hi']:.3f}]",
                     "verdict": verdict})
    return rows


def cost_table(cells: dict[tuple[str, str], list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Tokens, cap hits, and sample counts per cell."""
    rows = []
    for (benchmark, language), samples in sorted(cells.items()):
        words = [s.get("completion_words", 0) for s in samples]
        caps = sum(1 for s in samples if s.get("cap_hit_approx"))
        rows.append({
            "benchmark": benchmark, "language": language, "n": len(samples),
            "mean_words": round(sum(words) / len(words), 1) if words else 0.0,
            "max_words": max(words) if words else 0,
            "cap_hits": caps,
        })
    return rows


def mgsm_check(
    values: list[float], subset: list[bool], n_draws: int = 10000, seed: int = 47
) -> dict[str, float]:
    """Full-set vs mgsm-subset accuracy with bootstrap intervals."""
    full = inf.item_bootstrap(values, n_draws=n_draws, seed=seed)
    part = [v for v, flag in zip(values, subset, strict=True) if flag]
    sub = inf.item_bootstrap(part, n_draws=n_draws, seed=seed + 1)
    return {"full": full["estimate"], "full_lo": full["lo"], "full_hi": full["hi"],
            "subset": sub["estimate"], "subset_lo": sub["lo"], "subset_hi": sub["hi"],
            "n_full": float(len(values)), "n_subset": float(len(part))}


def flores_table(
    adapt_by_lang: dict[str, list[float]],
    ind_by_lang: dict[str, list[float]],
    floor: float = 30.0,
) -> list[dict[str, Any]]:
    """Per-language chrF medians/means vs FLORES refs plus floor verdicts.

    Scores are per-item chrF++ (0-100) of the calibration translations
    against the target-language ref (adapt) and the Indonesian ref (ind).
    """
    import statistics

    rows = []
    for lang in sorted(adapt_by_lang):
        adapt = adapt_by_lang[lang]
        ind = ind_by_lang.get(lang, [])
        mean = statistics.fmean(adapt) if adapt else 0.0
        ind_mean = statistics.fmean(ind) if ind else 0.0
        rows.append({
            "language": lang, "n": len(adapt),
            "adapt_median": round(statistics.median(adapt), 2) if adapt else 0.0,
            "adapt_mean": round(mean, 2),
            "ind_median": round(statistics.median(ind), 2) if ind else 0.0,
            # Verdicts follow the gate's mean-based rule exactly (admission-step0).
            "floor": "pass" if mean >= floor else "fail",
            "leakage": "pass" if mean > ind_mean else "fail",
        })
    return rows


def provenance(log_files: list[str | Path]) -> dict[str, Any]:
    """Provenance record: commit plus sha256 of every source log."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "unknown"
    files = []
    for name in log_files:
        digest = hashlib.sha256(Path(name).read_bytes()).hexdigest()
        files.append({"path": str(name), "sha256": digest})
    return {"commit": commit, "logs": files}


def write_report(
    cells: dict[tuple[str, str], list[dict[str, Any]]],
    language_order: list[str],
    output_dir: str | Path,
    floor: dict[str, float] | None = None,
    ceiling_en: float | None = None,
    quality: dict[str, float] | None = None,
    fertility: dict[str, float] | None = None,
    exposure: dict[str, float] | None = None,
    target_codes: dict[str, str] | None = None,
    language_tiers: dict[str, int] | None = None,
    model_label: str | None = None,
    n_draws: int = 10000,
    seed: int = 47,
) -> dict[str, Any]:
    """Write every baseline table and figure; return artifact paths."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    benchmarks = sorted({benchmark for benchmark, _ in cells})
    tagged = f", {model_label}" if model_label else ""
    artifacts: dict[str, Any] = {"tables": {}, "figures": {}}
    table = baseline_table(cells, n_draws, seed)
    (out / "baseline_table.md").write_text(
        rep.render_markdown_table(
            table,
            ["benchmark", "language", "scorer", "n", "accuracy",
             "lo95", "hi95", "wilson_lo", "wilson_hi"],
        ),
        encoding="utf-8",
    )
    artifacts["tables"]["baseline"] = "baseline_table.md"
    by_benchmark: dict[str, dict[str, dict[str, float]]] = {}
    for row in table:
        by_benchmark.setdefault(row["benchmark"], {})[row["language"]] = row
    for benchmark in benchmarks:
        ordered = [lang for lang in language_order if lang in by_benchmark[benchmark]]
        rows = [by_benchmark[benchmark][lang] for lang in ordered]
        references = {}
        if benchmark == "medpool":
            references["chance"] = 0.25
        if floor and benchmark == "gsm8k":
            references.update({f"floor-{lang}": value for lang, value in sorted(floor.items())})
        if ceiling_en is not None:
            references["ceiling-en"] = ceiling_en
        artifacts["figures"][f"levels-{benchmark}"] = str(dot_interval_plot(
            ordered, [r["accuracy"] for r in rows], [r["lo95"] for r in rows],
            [r["hi95"] for r in rows], out / f"levels-{benchmark}.png",
            title=f"Baseline accuracy ({benchmark}{tagged}) with 95% intervals",
            reference_lines=references,
            groups=[f"tier {language_tiers.get(lang, 0)}" for lang in ordered]
            if language_tiers else None,
        ))
        paired = [(lang, scorer_gap(cells[(benchmark, lang)])) for lang in ordered]
        present = [(lang, gap) for lang, gap in paired if gap is not None]
        if present:
            artifacts["figures"][f"scorer-gap-{benchmark}"] = str(rep.forest_plot(
                [lang for lang, _ in present],
                [gap["estimate"] for _, gap in present],
                [gap["lo95"] for _, gap in present],
                [gap["hi95"] for _, gap in present],
                out / f"scorer-gap-{benchmark}.png",
                title=f"Tolerant-minus-strict accuracy gap ({benchmark}{tagged})",
            ))
    langs = [lang for lang in language_order if any((b, lang) in cells for b in benchmarks)]
    for benchmark in benchmarks:
        present = [lang for lang in langs if (benchmark, lang) in cells]
        scorers = {row["scorer"] for row in table if row["benchmark"] == benchmark}
        scorer = next(iter(scorers)) if len(scorers) == 1 else None
        if scorer is None or len(present) < 2:
            continue
        matrix, mdes, mcps = [], [], []
        for left in present:
            qrow, mrow, prow = [], [], []
            for right in present:
                a, b = paired_values(
                    cells[(benchmark, left)], cells[(benchmark, right)], scorer)
                pair = discordance_pair(a, b, len(a), seed)
                qrow.append(round(pair["discordance"], 4))
                mrow.append(round(pair["mde_paired"], 4))
                prow.append(pair["mcnemar_p"])
            matrix.append(qrow)
            mdes.append(mrow)
            mcps.append(prow)
        artifacts["figures"][f"discordance-{benchmark}"] = str(rep.accuracy_heatmap(
            present, present, matrix, out / f"discordance-{benchmark}.png",
            title=f"Pairwise discordance rate ({benchmark}{tagged})",
            colorbar_label="discordance rate",
        ))
        prow_rows = [
            {"pair": f"{left}-{right}", "n_shared": len(paired_values(
                cells[(benchmark, left)], cells[(benchmark, right)], scorer)[0]),
             "discordance": q, "mcnemar_p": p, "mde_paired": m}
            for left, qq, pp, mm in zip(present, matrix, mcps, mdes, strict=True)
            for right, q, p, m in zip(present, qq, pp, mm, strict=True)
            if left < right
        ]
        (out / f"pairs-{benchmark}.md").write_text(rep.render_markdown_table(
            prow_rows, ["pair", "n_shared", "discordance", "mcnemar_p", "mde_paired"]), encoding="utf-8")
        artifacts["tables"][f"pairs-{benchmark}"] = f"pairs-{benchmark}.md"
    fidelity_langs = [lang for lang in language_order
                      if (benchmarks[0], lang) in cells]
    shares = []
    for lang in fidelity_langs:
        raw = fidelity_shares(cells[(benchmarks[0], lang)])
        if target_codes and lang in target_codes:
            raw = grouped_fidelity(raw, target_codes[lang])
        shares.append(raw)
    if any(set(row) - {"unlabeled"} for row in shares):
        artifacts["figures"]["fidelity"] = str(stacked_share_plot(
            fidelity_langs, shares, out / "fidelity.png",
            title=(f"Output-language fidelity per eval language ({model_label})"
                   if model_label else
                   "Output-language fidelity per eval language")))
    if floor is not None and ceiling_en is not None and "gsm8k" in by_benchmark:
        verdicts = floor_verdicts(by_benchmark["gsm8k"], floor, ceiling_en)
        (out / "floor.md").write_text(rep.render_markdown_table(
            verdicts, ["language", "rule", "accuracy", "wilson", "verdict"]), encoding="utf-8")
        artifacts["tables"]["floor"] = "floor.md"
    (out / "cost.md").write_text(rep.render_markdown_table(
        cost_table(cells), ["benchmark", "language", "n", "mean_words", "max_words", "cap_hits"]),
        encoding="utf-8")
    artifacts["tables"]["cost"] = "cost.md"
    if exposure and fertility:
        for benchmark in benchmarks:
            points = [
                {"label": lang, "exposure": exposure[lang],
                 "accuracy": by_benchmark[benchmark][lang]["accuracy"],
                 "fertility": fertility.get(lang, 1.0),
                 "quality": (quality or {}).get(lang, 0.5)}
                for lang in language_order
                if lang in by_benchmark.get(benchmark, {}) and lang in exposure
            ]
            if points:
                key = f"exposure-{benchmark}"
                artifacts["figures"][key] = str(rep.exposure_scatter(
                    points, "exposure", out / f"{key}.png",
                    title=f"Baseline accuracy against exposure ({benchmark}{tagged})",
                    xlabel=(f"bits per byte ({model_label}, FLORES devtest)"
                            if model_label else
                            "bits per byte (FLORES devtest)")))
    return artifacts
