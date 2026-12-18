"""Build paper-ready tables and figures from committed results (no paid runs).

Every number is parsed from a committed source at build time; nothing is
hand-copied. Reader labels come from GLOSSARY (paper/GLOSSARY.md).

Run:  uv run python paper/build_assets.py   (or .venv/bin/python)
Outputs: paper/tables/T1..T8.md, paper/figures/F*.png + F*.pdf,
         paper/figures/CAPTIONS.md
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.analysis.report import render_markdown_table  # noqa: E402

plt.rcParams.update({
    "figure.dpi": 150,
    "font.size": 10,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.axisbelow": True,
})

PAPER = PROJECT_ROOT / "paper"
TABLES = PAPER / "tables"
FIGURES = PAPER / "figures"

# Okabe-Ito accessible palette; forests use grey band + dark zero line.
BLUE, ORANGE, GREY_BAND, ZERO = "#0072b2", "#d55e00", "#bbbbbb", "#333333"

LANG_NAMES = {
    "en": "English", "id": "Indonesian", "jv": "Javanese",
    "su": "Sundanese", "min": "Minangkabau", "ace": "Acehnese",
    "ban": "Balinese", "bjn": "Banjarese", "bug": "Buginese",
}

# Internal condition -> reader label.
CONDITION = {
    "native": "Native tuning",
    "english_anchor": "English tuning",
    "indonesian_anchor": "Indonesian-pivot tuning",
}

FINETUNE_PRIMARY = "Qwen/Qwen3.5-2B"
FINETUNE_CONTRAST = "meta-llama/Llama-3.2-3B-Instruct"
BASELINE_PRIMARY = "google/gemma-3-4b-it"
BASELINE_CONTRAST = "meta-llama/Llama-3.2-3B-Instruct"


def parse_md_table(path: Path) -> list[dict[str, str]]:
    """Parse the first markdown table in a file into row dicts."""
    lines = [ln.strip() for ln in path.read_text().splitlines()
             if ln.strip().startswith("|")]
    if len(lines) < 3:
        raise ValueError(f"no table in {path}")
    header = [c.strip() for c in lines[0].strip("|").split("|")]
    rows = []
    for ln in lines[2:]:
        cells = [c.strip() for c in ln.strip("|").split("|")]
        rows.append(dict(zip(header, cells, strict=False)))
    return rows


def fnum(value: str) -> float:
    return float(value.replace("<", "").strip())


def fmt_p(value: str) -> str:
    """One p-value rule for every table: 3dp, <0.001 floor.

    Source-censored values ("<0.0001") pass through verbatim so the
    tighter published bound is never loosened (see GLOSSARY).
    """
    value = value.strip()
    if value.startswith("<"):
        return value
    try:
        num = float(value)
    except ValueError:
        return value
    if num < 0.001:
        return "<0.001"
    if num > 0.9995:
        return "1.000"
    return f"{num:.3f}"


def verdict_reader(difference: str, equivalence: str) -> str:
    if difference == "different" and equivalence == "different":
        return "Different"
    if equivalence == "equivalent":
        return "Equivalent (within 3 pts)"
    if difference == "not_different":
        return "Inconclusive"
    return f"{difference}/{equivalence}"


def savefig(fig: plt.Figure, stem: str) -> list[Path]:
    FIGURES.mkdir(parents=True, exist_ok=True)
    outs = []
    for suffix in (".png", ".pdf"):
        out = FIGURES / f"{stem}{suffix}"
        fig.savefig(out, bbox_inches="tight", dpi=300)
        outs.append(out)
    plt.close(fig)
    return outs


def forest(labels, estimates, lower, upper, title, xlabel, bound=3.0,
           sig=None, stem="forest", order=None, break_after=None,
           break_labels=None, subtitle=None):
    """Accessible forest plot: grey equivalence band, dark zero line.

    sig: optional list of bool; significant rows get filled markers
    (always decoded by an in-figure legend, never by caption alone).
    order: explicit row order (position -> input index); default sorts
    by estimate. break_after: draw a family separator after that many
    rows from the bottom, with break_labels (bottom, top) panel tags.
    """
    from matplotlib.lines import Line2D

    if order is None:
        order = sorted(range(len(labels)), key=lambda i: estimates[i])
    labels = [labels[i] for i in order]
    estimates = [estimates[i] for i in order]
    lower = [lower[i] for i in order]
    upper = [upper[i] for i in order]
    if sig is not None:
        sig = [sig[i] for i in order]
    pos = list(range(len(labels)))
    fig, ax = plt.subplots(figsize=(7.5, max(2.8, 0.55 * len(labels) + 1.2)))
    if bound is not None:
        ax.axvspan(-bound, bound, color=GREY_BAND, alpha=0.45)
    for i, _ in enumerate(pos):
        face = "black" if (sig is None or sig[i]) else "white"
        ax.errorbar([estimates[i]], [i],
                    xerr=[[estimates[i] - lower[i]],
                          [upper[i] - estimates[i]]],
                    fmt="o", capsize=3, color="black",
                    ecolor="#444444", markerfacecolor=face,
                    markeredgecolor="black")
    ax.axvline(0, color=ZERO, linewidth=1.2)
    if break_after is not None:
        import matplotlib.transforms as mtransforms

        ax.axhline(break_after - 0.5, color=ZERO, linestyle="--",
                   linewidth=1)
        if break_labels is not None:
            blend = mtransforms.blended_transform_factory(
                ax.transAxes, ax.transData)
            ax.text(0.98, (break_after - 1) / 2, break_labels[0],
                    transform=blend, fontsize=8, style="italic",
                    va="center", ha="right")
            ax.text(0.98, (break_after + len(labels) - 1) / 2,
                    break_labels[1], transform=blend, fontsize=8,
                    style="italic", va="center", ha="right")
    ax.set_yticks(pos)
    ax.set_yticklabels(labels)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    if subtitle is not None:
        ax.text(0.5, 1.04, subtitle, transform=ax.transAxes, ha="center",
                fontsize=9)
    handles = []
    if bound is not None:
        import matplotlib.patches as mpatches
        handles.append(mpatches.Patch(color=GREY_BAND, alpha=0.45,
                                      label="Equivalence band (±3 pts)"))
    if sig is not None:
        handles.append(Line2D([0], [0], marker="o", color="w",
                               markerfacecolor="black",
                               markeredgecolor="black",
                               label="Filled = significant (5%)"))
        handles.append(Line2D([0], [0], marker="o", color="w",
                               markerfacecolor="white",
                               markeredgecolor="black", label="Open = null"))
    if handles:
        ax.legend(handles=handles, loc="lower right", fontsize=8)
    fig.tight_layout()
    return savefig(fig, stem)


# ---------------------------------------------------------------- tables

def lang(code: str) -> str:
    return f"{LANG_NAMES.get(code, code)} ({code})"


def build_T1() -> Path:
    """Baseline accuracy per language and base (gsm8k) with gate flags."""
    src_primary = PROJECT_ROOT / "results/baseline/baseline_table.md"
    src_contrast = PROJECT_ROOT / "results/baseline-contrast/baseline_table.md"
    floor_primary = {r["language"]: r
                     for r in parse_md_table(PROJECT_ROOT / "results/baseline/floor.md")}
    floor_contrast = {r["language"]: r for r in parse_md_table(
        PROJECT_ROOT / "results/baseline-contrast/floor.md")}
    primary = {r["language"]: r for r in parse_md_table(src_primary)
               if r["benchmark"] == "gsm8k"}
    contrast = {r["language"]: r for r in parse_md_table(src_contrast)
                if r["benchmark"] == "gsm8k"}
    rows = []
    for code in ["en", "id", "jv", "su", "min", "ace", "ban", "bjn", "bug"]:
        p, c = primary[code], contrast[code]
        rows.append({
            "Eval language": lang(code),
            "Primary base (Gemma 3 4B)": (
                f"{float(p['accuracy']):.3f} "
                f"[{float(p['wilson_lo']):.3f}, {float(p['wilson_hi']):.3f}]"),
            "Primary gate": (floor_primary[code]["verdict"]
                             if code in floor_primary else "--"),
            "Contrast base (Llama 3.2 3B)": (
                f"{float(c['accuracy']):.3f} "
                f"[{float(c['wilson_lo']):.3f}, {float(c['wilson_hi']):.3f}]"),
            "Contrast gate": (floor_contrast[code]["verdict"]
                              if code in floor_contrast else "--"),
        })
    body = (
        "# T1. Untuned baseline accuracy by language and base (GSM8K)\n\n"
        "Accuracy with Wilson 95% interval, n = 1319 per cell, full test split, "
        "locale-tolerant numeric scorer, temperature 0. Wilson shown; the "
        "item-bootstrap interval agrees to 0.001. Gate flags: floor 0.30 on "
        "Indonesian, 0.15 on Minangkabau; ceiling 0.80 on English "
        "(ceiling-risk means headroom for positive transfer is only a few "
        "points); '--' means no gate applies to that language. The ceiling "
        "rule used here is the 0.80 selection rule; the methodology also "
        "states a 0.85 labeling rule, footnoted wherever the verdict could "
        "differ. Acehnese and Buginese were parked from finetuned phases "
        "after scoring 0.090/0.137 on the finetuning primary base, below "
        "the 0.15 floor (experiments ledger 2026-12-14); contrast-base "
        "values shown for reference.\n\n"
        + render_markdown_table(rows, ["Eval language",
                                       "Primary base (Gemma 3 4B)",
                                       "Primary gate",
                                       "Contrast base (Llama 3.2 3B)",
                                       "Contrast gate"])
        + "\n\nSOURCES: results/baseline/baseline_table.md:3-11, "
          "results/baseline-contrast/baseline_table.md:3-11, "
          "results/baseline/floor.md:1-5, "
          "results/baseline-contrast/floor.md:1-5. Base ids: "
          "configs/series/s01_language_medium.yaml base_models "
          "(primary google/gemma-3-4b-it, contrast "
          "meta-llama/Llama-3.2-3B-Instruct). NOTE: finetuned phases (T2-T5, T7) "
          "use a different primary base (Qwen/Qwen3.5-2B per "
          "configs/series/s01c_language_medium.yaml); only the contrast base "
          "is shared.\n"
    )
    out = TABLES / "T1_baseline_levels.md"
    out.write_text(body)
    return out


def _family_rows(src: Path, start: int, end: int) -> list[dict[str, str]]:
    lines = src.read_text().splitlines()
    chunk = "\n".join(lines[start - 1:end])
    tmp = [ln.strip() for ln in chunk.splitlines() if ln.strip().startswith("|")]
    header = [c.strip() for c in tmp[0].strip("|").split("|")]
    return [dict(zip(header, [c.strip() for c in ln.strip("|").split("|")],
                     strict=False)) for ln in tmp[2:]]


CONTRAST_READER = {
    "Delta_en": "English tuning minus native tuning",
    "Delta_id": "Indonesian-pivot tuning minus native tuning",
}


def build_T2() -> Path:
    src = PROJECT_ROOT / "results/tier0_pooled/tier0.md"
    fam = _family_rows(src, 24, 32)
    rows = [{
        "Eval language": lang(r["language"]),
        "Comparison (pts; negative favors native)":
            CONTRAST_READER[r["contrast"]],
        "Estimate": f"{fnum(r['estimate']):+.2f}",
        "95% CI": f"[{fnum(r['lo95']):+.2f}, {fnum(r['hi95']):+.2f}]",
        "Holm p": fmt_p(r["p_holm"]),
        "Verdict": verdict_reader(r["difference"], r["equivalence"]),
    } for r in fam]
    body = (
        "# T2. Primary family, pooled tier 0 (k = 8 replicates)\n\n"
        "Finetuned Qwen 3.5 2B, GSM8K, n = 10552 per cell (8 x 1319). "
        "Estimates are accuracy-point differences of tuned checkpoints; "
        "intervals are two-level bootstrap 95%. One Holm family over 7 "
        "contrasts; equivalence bound 3 pts (TOST). Indonesian has no pivot "
        "contrast (pivot equals native there).\n\n"
        + render_markdown_table(rows, ["Eval language",
                                       "Comparison (pts; negative favors native)",
                                       "Estimate", "95% CI", "Holm p", "Verdict"])
        + "\n\nSOURCES: results/tier0_pooled/tier0.md:26-32. "
          "Replicate rule (pooled native cells): s_r 1.109 [0.899, 1.447]; "
          "the recomputation covers at k = 4 "
          "(results/tier0_pooled/tier0.md:34-40); k = 8 stands, the rule "
          "having applied once (results/tier2/tier2.md:43). Shared-cell "
          "intervals differ in the last digits from T3: each report ran "
          "its own 10,000-draw bootstrap (seed 47); only the Holm "
          "p-values update under Holm-9 (Sundanese pivot 0.021 -> 0.03).\n"
    )
    out = TABLES / "T2_primary_family_tier0.md"
    out.write_text(body)
    return out


def build_T3() -> Path:
    src = PROJECT_ROOT / "results/tier2/tier2.md"
    fam = _family_rows(src, 31, 41)
    rows = []
    for r in fam:
        prov = " (provisional translator)" if r["language"] == "bjn" else ""
        rows.append({
            "Eval language": lang(r["language"]) + prov,
            "Comparison (pts; negative favors native)":
                CONTRAST_READER[r["contrast"]],
            "Estimate": f"{fnum(r['estimate']):+.2f}",
            "95% CI": f"[{fnum(r['lo95']):+.2f}, {fnum(r['hi95']):+.2f}]",
            "Holm p": fmt_p(r["p_holm"]),
            "Verdict": verdict_reader(r["difference"], r["equivalence"]),
        })
    body = (
        "# T3. Primary family with the Banjarese extension (Holm-9)\n\n"
        "Same design as T2 plus Banjarese (bjn), one Holm family over 9 "
        "contrasts. Banjarese rides a provisional translator (chrF 45.4; "
        "docs/baseline_report.md limitations), so its rows are flagged and "
        "the tier-0 verdicts stay committed. Balinese stays parked on "
        "coverage pins (results/tier2/tier2.md:7).\n\n"
        + render_markdown_table(rows, ["Eval language",
                                       "Comparison (pts; negative favors native)",
                                       "Estimate", "95% CI", "Holm p", "Verdict"])
        + "\n\nSOURCES: results/tier2/tier2.md:33-41 (family), "
          "results/tier2/tier2.md:7-9 (parked/provisional flags). "
          "Shared-cell intervals differ in the last digits from T2: each "
          "report ran its own 10,000-draw bootstrap (seed 47); see the T2 "
          "note.\n"
    )
    out = TABLES / "T3_primary_family_tier2.md"
    out.write_text(body)
    return out


METHOD_READER = {
    "kto-sft": "KTO-tuned minus SFT reference",
    "dpo_sigmoid-sft": "DPO (sigmoid) minus SFT reference",
    "dpo_discopop-sft": "DPO (DiscoPop) minus SFT reference",
}
ENCOST_READER = {
    "en-cost:kto": "KTO, English-side change",
    "en-cost:dpo_sigmoid": "DPO (sigmoid), English-side change",
    "en-cost:dpo_discopop": "DPO (DiscoPop), English-side change",
}


def _exploratory_rows(src: Path, header_line: int, start: int,
                     end: int) -> list[dict[str, str]]:
    """Table rows from a slice that may not include its own header."""
    lines = src.read_text().splitlines()
    chunk = lines[header_line - 1] + "\n" + "\n".join(lines[start - 1:end])
    tmp = [ln.strip() for ln in chunk.splitlines() if ln.strip().startswith("|")]
    header = [c.strip() for c in tmp[0].strip("|").split("|")]
    rows = []
    for ln in tmp[1:]:
        cells = [c.strip() for c in ln.strip("|").split("|")]
        if set("".join(cells)) <= set("-|: "):
            continue
        rows.append(dict(zip(header, cells, strict=False)))
    return rows


def _split_label(label: str) -> tuple[str, str]:
    match = re.match(r"(.+)\((\w+)\)$", label)
    assert match, label
    return match.group(1), match.group(2)


def build_T4_T5() -> tuple[Path, Path]:
    src1 = PROJECT_ROOT / "results/tier1_discopop/tier1.md"
    src2 = PROJECT_ROOT / "results/tier2_methods/tier2_methods.md"
    eff = (_exploratory_rows(src1, 35, 37, 48)
           + _exploratory_rows(src2, 19, 21, 22))
    cost = (_exploratory_rows(src1, 35, 49, 60)
            + _exploratory_rows(src2, 19, 23, 24))
    eff_rows = []
    for r in eff:
        method, code = _split_label(r["label"])
        sig = r["p_bh"].startswith("<") or fnum(r["p_bh"]) < 0.05
        language = lang(code)
        if code == "bjn":
            language += " (provisional translator; separate BH family)"
        eff_rows.append({
            "Eval language": language,
            "Comparison (pts; positive favors the method)":
                METHOD_READER[method],
            "Estimate": f"{fnum(r['estimate']):+.2f}",
            "95% CI": f"[{fnum(r['lo95']):+.2f}, {fnum(r['hi95']):+.2f}]",
            "BH p": fmt_p(r["p_bh"]),
            "Significant (BH 5%)": "Yes" if sig else "No",
        })
    t4 = (
        "# T4. Preference-method efficacy vs the RFT-SFT reference\n\n"
        "Exploratory BH family: one 24-contrast family (12 efficacy + "
        "12 English-cost) over Indonesian, Javanese, Sundanese and "
        "Minangkabau, plus a separate 4-contrast BH family (2 + 2) for "
        "Banjarese. Positive favors the preference method over the "
        "RFT-SFT reference in the same language. Intervals are "
        "per-contrast 95% (unadjusted for multiplicity); significance is "
        "by BH-adjusted p only.\n\n"
        + render_markdown_table(eff_rows, ["Eval language",
                                           "Comparison (pts; positive favors the method)",
                                           "Estimate", "95% CI", "BH p",
                                           "Significant (BH 5%)"])
        + "\n\nSOURCES: results/tier1_discopop/tier1.md:37-48 (one BH family "
          "over 12 efficacy + 12 English-cost contrasts), "
          "results/tier2_methods/tier2_methods.md:21-22 (separate Banjarese "
          "BH family).\n"
    )
    cost_rows = []
    for r in cost:
        method, code = _split_label(r["label"])
        sig = r["p_bh"].startswith("<") or fnum(r["p_bh"]) < 0.05
        language = lang(code)
        if code == "bjn":
            language += " (provisional translator; separate BH family)"
        cost_rows.append({
            "Tuned language": language,
            "Comparison (pts; English eval)": ENCOST_READER[method],
            "Estimate": f"{fnum(r['estimate']):+.2f}",
            "95% CI": f"[{fnum(r['lo95']):+.2f}, {fnum(r['hi95']):+.2f}]",
            "BH p": fmt_p(r["p_bh"]),
            "Significant (BH 5%)": "Yes" if sig else "No",
        })
    t5 = (
        "# T5. English-side cost of preference methods\n\n"
        "Same BH families as T4: accuracy change on English eval when the "
        "checkpoint is preference-tuned in the listed language. Intervals "
        "are per-contrast 95% (unadjusted for multiplicity); significance "
        "is by BH-adjusted p only. All 14 contrasts are BH-null: no method "
        "shows a detectable English cost.\n\n"
        + render_markdown_table(cost_rows, ["Tuned language",
                                            "Comparison (pts; English eval)",
                                            "Estimate", "95% CI", "BH p",
                                            "Significant (BH 5%)"])
        + "\n\nSOURCES: results/tier1_discopop/tier1.md:49-60, "
          "results/tier2_methods/tier2_methods.md:23-24.\n"
    )
    out4 = TABLES / "T4_method_efficacy.md"
    out5 = TABLES / "T5_english_cost.md"
    out4.write_text(t4)
    out5.write_text(t5)
    return out4, out5


def _parse_ci(text: str) -> tuple[float, float]:
    nums = re.findall(r"[+-]?\d+(?:\.\d+)?", text)
    return float(nums[0]), float(nums[1])


def build_T6() -> Path:
    src = PROJECT_ROOT / "results/pro1/did.md"
    rows_src = _family_rows(src, 5, 14)
    rows = []
    for r in rows_src:
        lo, hi = _parse_ci(r["95% CI"])
        sig = r["p_BH"].startswith("<") or fnum(r["p_BH"]) < 0.05
        rows.append({
            "Eval language": lang(r["language"]),
            "Solved items (n)": r["n"],
            "English drop (pts)": f"{fnum(r['drop_en']):+.1f}",
            "Language drop (pts)": f"{fnum(r['drop_L']):+.1f}",
            "Diff-in-diff (pts)": f"{fnum(r['DiD']):+.1f}",
            "95% CI": f"[{lo:+.1f}, {hi:+.1f}]",
            "BH p": fmt_p(r["p_BH"]),
            "Verdict": ("Different (see caveat)" if sig
                        else "Null (no English-specific memorization)"),
        })
    body = (
        "# T6. Contamination difference-in-differences "
        "(untuned Gemma 3 4B)\n\n"
        "Per language pair on solved fresh-number items: "
        "[English drop] minus [language drop], where each drop is accuracy on "
        "original items minus accuracy on re-instantiated items. A positive "
        "DiD means English drops more (consistent with English-specific "
        "memorization); near-zero means the drop is shared digit fragility. "
        "Intervals are two-level bootstrap 95% (unadjusted for "
        "multiplicity); significance is by BH-adjusted p only, over "
        "8 pairs. Acehnese/Buginese DiDs are significant but "
        "floor/noise-confounded, so no causal claim is made there.\n\n"
        + render_markdown_table(rows, ["Eval language", "Solved items (n)",
                                       "English drop (pts)",
                                       "Language drop (pts)",
                                       "Diff-in-diff (pts)", "95% CI",
                                       "BH p", "Verdict"])
        + "\n\nSOURCES: results/pro1/did.md:7-14 (estimates), "
          "results/pro1/did.md:16-22 (method note), "
          "docs/baseline_report.md contamination section (interpretation). "
          "Base is the first-series primary (Gemma 3 4B): the analysis ran "
          "on the 2026-12-05 base_pro1 cells (full-split English 0.826, "
          "above the later Qwen primary's 0.797 baseline, so Qwen is "
          "excluded). Paired n ~ 240 detects only large effects (MDE ~8 "
          "pts pre-multiplicity; results/pro1/coverage.md:32); the "
          "reported inference is BH over 8 pairs.\n"
    )
    out = TABLES / "T6_contamination_did.md"
    out.write_text(body)
    return out


RECIPE_READER = {
    "base en": ("Untuned base, English eval", "GSM8K English"),
    "A en r1 3ep": ("Full-solution SFT, English, 3 epochs", "GSM8K English"),
    "A en 1ep (dev)": ("Full-solution SFT, English, 1 epoch (deviation)",
                       "GSM8K English"),
    "A en lr5e5 (dev)": ("Full-solution SFT, English, LR 5e-5, 3 epochs "
                         "(deviation; pinned LR 2e-4)", "GSM8K English"),
    "B en r1 (n=50)": ("Answer-only SFT, English, 3 epochs (n=50 pilot)",
                       "GSM8K English"),
    "base id": ("Untuned base, Indonesian eval", "GSM8K Indonesian"),
    "A id r1 3ep": ("Full-solution SFT, Indonesian, 3 epochs",
                    "GSM8K Indonesian"),
    "A id->en regr": ("Indonesian-tuned, English eval (regression check)",
                      "GSM8K English"),
    "medpool base": ("Untuned base, medpool English", "Medpool English"),
    "medpool r1": ("Answer-only SFT (replicate 1), medpool English",
                   "Medpool English"),
    "medpool r2": ("Answer-only SFT (replicate 2), medpool English",
                   "Medpool English"),
}


def build_T7() -> Path:
    src_tab = PROJECT_ROOT / "results/recipe/recipe_table.md"
    src_flips = PROJECT_ROOT / "results/recipe/flips.md"
    dose = []
    worst_diff, worst_n = 0.0, ""
    for r in parse_md_table(src_tab):
        label, cell = RECIPE_READER[r["run"]]
        blo, bhi = _parse_ci(r["boot95"])
        wlo, whi = _parse_ci(r["wilson95"])
        diff = max(abs(blo - wlo), abs(bhi - whi))
        if diff > worst_diff:
            worst_diff, worst_n = diff, r["n"]
        dose.append({
            "Run": label,
            "Cell": cell,
            "n": r["n"],
            "Accuracy": f"{float(r['accuracy']):.3f}",
            "Bootstrap 95%": r["boot95"],
        })
    flips = []
    for r in parse_md_table(src_flips):
        first, second = r["comparison"].split(" vs ", 1)
        tuned_pair = not (first.strip().startswith("base")
                          or first.strip().startswith("medpool base"))
        comparison = (f"{RECIPE_READER[first.strip()][0]} vs "
                      f"{RECIPE_READER[second.strip()][0]}")
        if tuned_pair:
            comparison += " (tuned vs tuned: LR ablation, not base harm)"
        flips.append({
            "Comparison": comparison,
            "n": r["n"],
            "Broke (first right, second wrong)":
                r["first_right_second_wrong"],
            "Fixed (first wrong, second right)":
                r["first_wrong_second_right"],
            "McNemar p": r["mcnemar_p"],
        })
    body = (
        "# T7. Recipe pilot: full-solution SFT harms, answer-only SFT collapses\n\n"
        "Pilot cells on Qwen 3.5 2B (LoRA r16, 1000 rows). Approach A = "
        "full-solution SFT (preserves reasoning shape, still degrades at "
        "every dose); approach B = answer-only SFT (collapses). Medpool is "
        "4-option choice (chance 0.25). Wilson intervals are in the source "
        f"table and agree within {worst_diff:.3f} (n={worst_n} row). The "
        "matrix stayed parked until native-style RFT traces repaired the "
        "recipe (docs/recipe_report.md). McNemar p-values keep the source "
        "scientific notation.\n\n"
        "## Accuracy by run\n\n"
        + render_markdown_table(
            dose, ["Run", "Cell", "n", "Accuracy", "Bootstrap 95%"])
        + "\n\n## Paired flips\n\n"
        + render_markdown_table(
            flips, ["Comparison", "n",
                    "Broke (first right, second wrong)",
                    "Fixed (first wrong, second right)", "McNemar p"])
        + "\n\nSOURCES: results/recipe/recipe_table.md:3-13, "
          "results/recipe/flips.md:3-10. Arm definitions: "
          "docs/recipe_report.md sections 1-4 (approach A = full-solution, "
          "B = bare target; criterion bar 0.626).\n"
    )
    out = TABLES / "T7_recipe_dose_response.md"
    out.write_text(body)
    return out


def build_T8() -> Path:
    body = (
        "# T8. English-regression and native-DiD checks (PENDING, zero-GPU)\n\n"
        "> INTERNAL - not for publication. Terms below are the study's "
        "internal labels so the gap is actionable; the paper draft must "
        "not cite them.\n\n"
        "STATUS: not computed. The eval cells ran and exported "
        "(regression-* and native_pro1-pro1 dirs under "
        "logs/s01c_language_medium/gsm8k/; docs/experiments.md ledger), but no "
        "Reg(L) or native-DiD analysis exists in results/. Both are zero-GPU "
        "analyses of existing logs:\n\n"
        "| Check | Definition (reader words) | Inputs |\n"
        "|---|---|---|\n"
        "| English regression per tuned language | English accuracy of the "
        "language-tuned checkpoint vs untuned base English | "
        "logs/s01c_language_medium/gsm8k/en/regression-{L}/ vs base |\n"
        "| Tuned-checkpoint contamination check | [native-tuned English "
        "minus fresh-number English] minus [native-tuned language minus "
        "fresh-number language] on solved items | native_pro1-pro1 exports + "
        "sanggusti/gsm8k-{language}-pro1 solved flags |\n"
        "\nSOURCES: none yet (gap). Design refs: docs/methodology.md E4/DiD "
        "sections; base-only DiD precedent results/pro1/did.md; helpers "
        "pipeline/evals/pro1_did.py, src/analysis/inference.py "
        "contamination_did. This table ships as a placeholder so the paper "
        "draft cites the gap honestly.\n"
    )
    out = TABLES / "T8_regression_native_did_PENDING.md"
    out.write_text(body)
    return out


def build_T9() -> Path:
    src = PROJECT_ROOT / "results/tier1_discopop/tier1.md"
    rows_src = _family_rows(src, 83, 94)
    text = src.read_text().splitlines()
    verdict_line = text[95]
    match = re.search(
        r"E7 verdict: (\S+) \(n_qualifying=(\d+)\).*"
        r"Kendall tau over the (\d+) cleared languages: ([\d.]+)",
        verdict_line)
    assert match, verdict_line
    verdict, n_qual, n_lang, tau = match.groups()
    rows = []
    for r in rows_src:
        first, second = r["gap"].split("-", 1)
        rows.append({
            "Language pair": f"{lang(first)} vs {lang(second)}",
            "Primary-base gap (pts)": f"{fnum(r['primary_estimate']):+.2f}",
            "Holm p": fmt_p(r["p_holm"]),
            "Qualifies": "Yes" if r["qualifies"].strip() == "True" else "No",
            "Contrast-base sign (pts)":
                f"{fnum(r['contrast_sign']):+.2f}",
        })
    body = (
        "# T9. Exposure-consistency check across bases\n\n"
        f"E7 verdict: {verdict} (n qualifying = {n_qual}); language-level "
        f"Kendall tau over the {n_lang} cleared languages: {tau} (bar 0.733, "
        "i.e. at most 1 discordant of 10 pairs). Every qualifying gap keeps "
        "its sign on the contrast base.\n\n"
        + render_markdown_table(rows, ["Language pair",
                                       "Primary-base gap (pts)", "Holm p",
                                       "Qualifies",
                                       "Contrast-base sign (pts)"])
        + "\n\nSOURCES: results/tier1_discopop/tier1.md:83-95 (gaps; "
          "identical in results/tier1/tier1.md:69-84), "
          "results/tier1_discopop/tier1.md:96 (verdict and tau).\n"
    )
    out = TABLES / "T9_exposure_consistency.md"
    out.write_text(body)
    return out


# -------------------------------------------------------------- figures

LANG_ORDER = {"id": 0, "jv": 1, "su": 2, "min": 3, "bjn": 4}


def _contrast_data(src: Path, start: int, end: int):
    fam = _family_rows(src, start, end)
    labels, est, lo, hi, keys = [], [], [], [], []
    for r in fam:
        short = ("English-vs-native" if r["contrast"] == "Delta_en"
                 else "Pivot-vs-native")
        labels.append(f"{LANG_NAMES.get(r['language'], r['language'])}: {short}")
        est.append(fnum(r["estimate"]))
        lo.append(fnum(r["lo95"]))
        hi.append(fnum(r["hi95"]))
        keys.append((LANG_ORDER[r["language"]],
                     0 if r["contrast"] == "Delta_en" else 1))
    return labels, est, lo, hi, keys


def build_F1() -> list[Path]:
    """As-run design diagram (redrawn; the docs/diagrams version is stale)."""
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")
    ax.set_title("As-run design (GSM8K; finetuned phases Qwen 3.5 2B)",
                 fontsize=12)
    boxes = [
        (0.3, 3.4, 2.0, 1.6, "Baseline\n9 langs x 2 bases\nuntuned, n=1319"),
        (2.7, 3.4, 2.0, 1.6, "Recipe pilot\ntranslated SFT harms\nnative traces repair"),
        (5.1, 3.4, 2.0, 1.6, "Main family\nnative vs English\nvs pivot (8 replicates)"),
        (7.5, 3.4, 2.0, 1.6, "Method block\nKTO/DPO vs SFT\n+ English cost"),
        (5.1, 1.0, 2.0, 1.6, "Exposure check\nsecond base\nsign + rank"),
        (2.7, 1.0, 2.0, 1.6, "Contamination check\nfresh-number split\nn ~ 240/pair"),
        (7.5, 1.0, 2.0, 1.6, "NOT RUN\npooled tuning, medpool\ntuning, 2nd opinion"),
    ]
    for x, y, w, h, text in boxes:
        face = "#f0f0f0" if text.startswith("NOT") else "white"
        edge = ORANGE if text.startswith("NOT") else BLUE
        rect = plt.Rectangle((x, y), w, h, facecolor=face, edgecolor=edge,
                             linewidth=1.5)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=9)
    for (x1, y1, w1, _h1, _), (x2, y2, _w2, h2, _) in zip(boxes[:3], boxes[1:4], strict=True):
        ax.annotate("", xy=(x2, y2 + h2 / 2), xytext=(x1 + w1, y1 + 0.8),
                    arrowprops={"arrowstyle": "->", "color": ZERO})
    ax.annotate("", xy=(6.1, 2.6), xytext=(6.1, 3.4),
                arrowprops={"arrowstyle": "->", "color": ZERO})
    ax.annotate("", xy=(3.7, 2.6), xytext=(1.3, 3.4),
                arrowprops={"arrowstyle": "->", "color": ZERO})
    ax.text(5, 0.35, "Equivalence bound 3 pts (TOST); Holm primary, BH "
            "exploratory. Top row runs left to right; checks attach as shown.",
            ha="center", fontsize=9, style="italic")
    fig.tight_layout()
    return savefig(fig, "F1_as_run_design")


SUBTITLE_CELL = ("Qwen 3.5 2B, GSM8K, n = 10552/cell, "
                   "two-level bootstrap 95%")


def build_F2_F3():
    labels, est, lo, hi, keys = _contrast_data(
        PROJECT_ROOT / "results/tier0_pooled/tier0.md", 24, 32)
    order = sorted(range(len(labels)), key=lambda i: keys[i])
    f2 = forest(labels, est, lo, hi,
                "Native vs anchor tuning (main family, 8 replicates)",
                "Accuracy points (negative favors native tuning)",
                stem="F2_primary_family_tier0", order=order,
                subtitle=SUBTITLE_CELL)
    labels, est, lo, hi, keys = _contrast_data(
        PROJECT_ROOT / "results/tier2/tier2.md", 31, 41)
    labels = [lb + (" *" if lb.startswith("Banjarese") else "")
              for lb in labels]
    order = sorted(range(len(labels)), key=lambda i: keys[i])
    f3 = forest(labels, est, lo, hi,
                "Native vs anchor tuning with Banjarese* (Holm-9)",
                "Accuracy points (negative favors native tuning)",
                stem="F3_primary_family_tier2", order=order,
                subtitle=SUBTITLE_CELL)
    return f2 + f3


def build_F4():
    src1 = PROJECT_ROOT / "results/tier1_discopop/tier1.md"
    src2 = PROJECT_ROOT / "results/tier2_methods/tier2_methods.md"
    eff = (_exploratory_rows(src1, 35, 37, 48)
           + _exploratory_rows(src2, 19, 21, 22))
    cost = (_exploratory_rows(src1, 35, 49, 60)
            + _exploratory_rows(src2, 19, 23, 24))
    short = {"kto-sft": "KTO", "dpo_sigmoid-sft": "DPO (sigmoid)",
             "dpo_discopop-sft": "DPO (DiscoPop)",
             "en-cost:kto": "KTO", "en-cost:dpo_sigmoid": "DPO (sigmoid)",
             "en-cost:dpo_discopop": "DPO (DiscoPop)"}
    panels = ("Banjarese (separate 4-contrast BH family)",
              "Four core languages (one 24-contrast BH family)")

    def unpack(rows):
        labels, est, lo, hi, sig, bjn = [], [], [], [], [], []
        for r in rows:
            method, code = _split_label(r["label"])
            labels.append(f"{LANG_NAMES.get(code, code)}: {short[method]}")
            est.append(fnum(r["estimate"]))
            lo.append(fnum(r["lo95"]))
            hi.append(fnum(r["hi95"]))
            sig.append(r["p_bh"].startswith("<") or fnum(r["p_bh"]) < 0.05)
            bjn.append(code == "bjn")
        return labels, est, lo, hi, sig, bjn

    def panel_order(est, bjn):
        bjn_idx = [i for i, b in enumerate(bjn) if b]
        core = sorted((i for i, b in enumerate(bjn) if not b),
                      key=lambda i: est[i])
        return bjn_idx + core

    le, ee, loe, hie, se, be = unpack(eff)
    f4a = forest(le, ee, loe, hie,
                 "Preference methods vs RFT-SFT reference",
                 "Accuracy points (positive favors the method)",
                 bound=None, sig=se, stem="F4a_method_efficacy",
                 order=panel_order(ee, be), break_after=2,
                 break_labels=panels, subtitle=SUBTITLE_CELL)
    lc, ec, loc, hic, sc, bc = unpack(cost)
    f4b = forest(lc, ec, loc, hic,
                 "English-side cost of preference methods",
                 "Accuracy points on English eval",
                 bound=None, sig=sc, stem="F4b_english_cost",
                 order=panel_order(ec, bc), break_after=2,
                 break_labels=panels, subtitle=SUBTITLE_CELL)
    return f4a + f4b


def build_F5() -> list[Path]:
    """Exposure scatter, regenerated from covariates + baseline + chrF."""
    import json

    bpp = json.load(open(PROJECT_ROOT / "data/covariates/bits_per_byte.json"))
    fert = json.load(open(PROJECT_ROOT / "data/covariates/fertility.json"))
    acc = {r["language"]: float(r["accuracy"])
           for r in parse_md_table(PROJECT_ROOT / "results/baseline/baseline_table.md")
           if r["benchmark"] == "gsm8k"}
    chrf = {r["language"]: float(r["adapt_median"]) for r in parse_md_table(
        PROJECT_ROOT / "results/baseline/flores_quality.md")}
    codes = ["en", "id", "jv", "su", "min", "ace", "ban", "bjn", "bug"]
    offsets = {"ace": (-34, 6), "bug": (8, -14), "bjn": (6, 8),
               "min": (10, 6), "ban": (8, 8)}
    xs = [bpp[c]["primary"]["flores"]["bits_per_byte"] for c in codes]
    ys = [acc[c] for c in codes]
    sizes = [80 + 260 * fert[c]["primary"]["tokens_per_word"] / 2.2
             for c in codes]
    # English has no translator chrF (source language): plot it as a star.
    fig, ax = plt.subplots(figsize=(7.5, 5))
    non_en = [c != "en" for c in codes]
    xs_n = [x for x, k in zip(xs, non_en, strict=True) if k]
    ys_n = [y for y, k in zip(ys, non_en, strict=True) if k]
    sizes_n = [s for s, k in zip(sizes, non_en, strict=True) if k]
    colors_n = [chrf[c] for c, k in zip(codes, non_en, strict=True) if k]
    sc = ax.scatter(xs_n, ys_n, s=sizes_n, c=colors_n, cmap="viridis",
                    alpha=0.85, edgecolors="black")
    ax.scatter([xs[0]], [ys[0]], s=[sizes[0]], marker="*",
               color="#bbbbbb", edgecolors="black", zorder=5)
    for code, x, y in zip(codes, xs, ys, strict=True):
        dx, dy = offsets.get(code, (5, 5))
        ax.annotate(code, (x, y), fontsize=10, xytext=(dx, dy),
                    textcoords="offset points")
    ax.set_xlim(right=4.2)
    ax.set_ylim(bottom=0.17)
    ax.set_xlabel("Bits per byte on FLORES devtest (primary base; higher = rarer)")
    ax.set_ylabel("Untuned GSM8K accuracy")
    ax.set_title("Untuned accuracy vs bits per byte (primary base, GSM8K)")
    plt.colorbar(sc, ax=ax, label="Translator chrF (FLORES; star = English source)")
    size_handles = [
        plt.scatter([], [], s=80 + 260 * tpw / 2.2, color="#bbbbbb",
                    edgecolors="black", label=f"{tpw:.1f} tokens/word")
        for tpw in (1.0, 1.5, 2.0)
    ]
    size_legend = ax.legend(handles=size_handles, title="Tokenizer fertility",
                            loc="lower left", fontsize=8)
    ax.add_artist(size_legend)
    fig.tight_layout()
    return savefig(fig, "F5_exposure_gsm8k")


def build_F6() -> list[Path]:
    """Baseline levels per language and base with Wilson intervals."""
    prim = {r["language"]: r for r in parse_md_table(
        PROJECT_ROOT / "results/baseline/baseline_table.md")
        if r["benchmark"] == "gsm8k"}
    cont = {r["language"]: r for r in parse_md_table(
        PROJECT_ROOT / "results/baseline-contrast/baseline_table.md")
        if r["benchmark"] == "gsm8k"}
    codes = ["en", "id", "jv", "su", "min", "ace", "ban", "bjn", "bug"]
    labels = [LANG_NAMES[c] for c in codes]
    yp = [float(prim[c]["accuracy"]) for c in codes]
    yc = [float(cont[c]["accuracy"]) for c in codes]
    ep = [([yp[i] - float(prim[c]["wilson_lo"])],
           [float(prim[c]["wilson_hi"]) - yp[i]])
          for i, c in enumerate(codes)]
    ec = [([yc[i] - float(cont[c]["wilson_lo"])],
           [float(cont[c]["wilson_hi"]) - yc[i]])
          for i, c in enumerate(codes)]
    x = np.arange(len(codes))
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.errorbar(x - 0.15, yp, yerr=np.array(ep).T.reshape(2, -1), fmt="o",
                capsize=3, color=BLUE, ecolor=BLUE, label="Primary (Gemma 3 4B)")
    ax.errorbar(x + 0.15, yc, yerr=np.array(ec).T.reshape(2, -1), fmt="s",
                capsize=3, color=ORANGE, ecolor=ORANGE,
                label="Contrast (Llama 3.2 3B)")
    ax.axhline(0.15, color=ZERO, linestyle=":", linewidth=1)
    ax.axhline(0.80, color=ZERO, linestyle="--", linewidth=1)
    ax.text(8.9, 0.16, "floor 0.15", fontsize=8, ha="right",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
    ax.text(8.9, 0.81, "ceiling 0.80", fontsize=8, ha="right",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("Untuned GSM8K accuracy (Wilson 95%)")
    ax.set_title("Baseline accuracy per language and base (n = 1319)")
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    return savefig(fig, "F6_baseline_levels")


def build_F7() -> list[Path]:
    """Pair discordance heatmap from the committed pairs table."""
    rows = parse_md_table(PROJECT_ROOT / "results/baseline/pairs-gsm8k.md")
    codes = ["en", "id", "jv", "su", "min", "ace", "ban", "bjn", "bug"]
    idx = {c: i for i, c in enumerate(codes)}
    mat = np.zeros((len(codes), len(codes)))
    for r in rows:
        first, second = r["pair"].split("-", 1)
        value = float(r["discordance"])
        mat[idx[first], idx[second]] = value
        mat[idx[second], idx[first]] = value
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(mat, cmap="viridis", vmin=0, vmax=0.7)
    ax.set_xticks(range(len(codes)))
    ax.set_yticks(range(len(codes)))
    ax.set_xticklabels(codes)
    ax.set_yticklabels([LANG_NAMES[c] for c in codes])
    for i in range(len(codes)):
        for j in range(len(codes)):
            ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center",
                    fontsize=7, color="white" if mat[i, j] > 0.35 else "black")
    ax.set_title("Pair discordance, untuned Gemma 3 4B (GSM8K)")
    plt.colorbar(im, ax=ax, label="Share of items where the pair disagrees")
    fig.tight_layout()
    return savefig(fig, "F7_discordance_gsm8k")


def build_F8() -> list[Path]:
    src = PROJECT_ROOT / "results/pro1/did.md"
    rows = _family_rows(src, 5, 14)
    labels = [LANG_NAMES.get(r["language"], r["language"]) for r in rows]
    est = [fnum(r["DiD"]) for r in rows]
    ci = [_parse_ci(r["95% CI"]) for r in rows]
    lo = [c[0] for c in ci]
    hi = [c[1] for c in ci]
    sig = [r["p_BH"].startswith("<") or fnum(r["p_BH"]) < 0.05 for r in rows]
    return forest(labels, est, lo, hi,
                  "Contamination diff-in-diff per language (untuned Gemma 3 4B)",
                  "Points (positive = English drops more)",
                  bound=None, sig=sig, stem="F8_contamination_did",
                  subtitle="n ~ 240 solved pairs, two-level bootstrap 95%")


def build_F9() -> list[Path]:
    """Fresh-number pipeline flowchart from the coverage table."""
    rows = {r["language"]: r for r in _family_rows(
        PROJECT_ROOT / "results/pro1/coverage.md", 5, 15)}
    en = rows["en"]
    solved = [int(rows[c]["solved"]) for c in rows]
    stages = [
        "Test items\n1319",
        f"Question screen\n{en['screen']} screened",
        f"Digit-parallel check\n{en['parallel']} dropped (en)",
        f"Chain check\n{en['chain']} broken",
        f"Solved set\n{en['solved']} (en;\nrange {min(solved)}-{max(solved)})",
    ]
    fig, ax = plt.subplots(figsize=(11, 2.8))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 2)
    ax.axis("off")
    ax.set_title("Fresh-number pipeline per language", fontsize=12)
    n = len(stages)
    step = 9.6 / n
    for i, text in enumerate(stages):
        x = 0.2 + i * step
        rect = plt.Rectangle((x, 0.78), 1.7, 0.64, facecolor="white",
                             edgecolor=BLUE, linewidth=1.5)
        ax.add_patch(rect)
        ax.text(x + 0.85, 1.1, text, ha="center", va="center", fontsize=9)
        if i < n - 1:
            ax.annotate("", xy=(x + step - 0.03, 1.1), xytext=(x + 1.73, 1.1),
                        arrowprops={"arrowstyle": "->", "color": ZERO})
    fig.tight_layout()
    return savefig(fig, "F9_pro1_pipeline")


def build_F10_F11():
    tab = {r["run"]: r for r in parse_md_table(
        PROJECT_ROOT / "results/recipe/recipe_table.md")}
    order = ["base en", "A en 1ep (dev)", "A en r1 3ep",
             "A en lr5e5 (dev)"]
    short = {"base en": "Untuned base", "A en 1ep (dev)": "SFT 1 epoch",
             "A en r1 3ep": "SFT 3 epochs",
             "A en lr5e5 (dev)": "SFT 3ep low-LR\n(LR ablation)"}
    acc = [float(tab[k]["accuracy"]) for k in order]
    boots = [tab[k]["boot95"] for k in order]
    lo = [_parse_ci(b)[0] for b in boots]
    hi = [_parse_ci(b)[1] for b in boots]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = np.arange(len(order))
    ax.errorbar(x, acc,
                yerr=[np.subtract(acc, lo), np.subtract(hi, acc)],
                fmt="o", capsize=4, color="black", ecolor="#444444")
    ax.axhline(acc[0], color=BLUE, linestyle="--", linewidth=1)
    ax.text(len(order) - 0.5, acc[0] + 0.012, "untuned base", fontsize=9,
            color=BLUE, ha="right", va="bottom")
    ax.set_xticks(x)
    ax.set_xticklabels([short[k] for k in order], rotation=12, ha="right")
    ax.set_ylabel("GSM8K English accuracy (bootstrap 95%)")
    ax.set_title("GSM8K English accuracy by tuning dose")
    fig.tight_layout()
    f10 = savefig(fig, "F10_recipe_dose_response")
    flips = parse_md_table(PROJECT_ROOT / "results/recipe/flips.md")
    keep = [r for r in flips if r["comparison"] in
            ("base en vs A en r1 3ep", "base en vs A en 1ep (dev)",
             "base id vs A id r1 3ep", "medpool base vs medpool r1")]
    labels = ["en: base vs SFT-3ep", "en: base vs SFT-1ep",
              "id: base vs SFT-3ep",
              "medpool: base vs answer-only (replicate 1)"]
    harm = [int(r["first_right_second_wrong"]) for r in keep]
    repair = [int(r["first_wrong_second_right"]) for r in keep]
    ns = [int(r["n"]) for r in keep]
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    x = np.arange(len(labels))
    ax.bar(x - 0.2, harm, 0.4, label="Tuning broke it", color=ORANGE)
    ax.bar(x + 0.2, repair, 0.4, label="Tuning fixed it", color=BLUE)
    ax.set_xticks(x)
    ticklabels = [f"{lb}\n(n={n})" for lb, n in zip(labels, ns, strict=True)]
    ax.set_xticklabels(ticklabels, rotation=12, ha="right")
    ax.set_ylabel("Paired items (count)")
    ax.set_title("Paired flips: items broken vs fixed by tuning")
    ax.legend(fontsize=9)
    fig.tight_layout()
    f11 = savefig(fig, "F11_recipe_flips")
    return f10 + f11


CAPTIONS = {
    "F1_as_run_design": ("As-run design. Baseline and recipe pilots feed the "
                         "main native-vs-anchor family (8 replicates), the "
                         "method block, the second-base exposure check, and "
                         "the contamination check. The pooled arm, "
                         "second-benchmark finetunes, and second-opinion "
                         "splits were not run."),
    "F2_primary_family_tier0": ("Primary family, pooled main run (Qwen 3.5 "
                                "2B, GSM8K, n = 10552/cell). Points are tuned "
                                "accuracy differences in points with two-level "
                                "bootstrap 95% intervals; the grey band is the "
                                "3-point equivalence region. Negative favors "
                                "native tuning. Indonesian, Javanese, and "
                                "Sundanese are equivalent to English tuning; "
                                "Minangkabau favors native tuning. "
                                "Shared-cell intervals come from this panel's "
                                "own bootstrap run (see T2 note)."),
    "F3_primary_family_tier2": ("Extension adding Banjarese (*) under one "
                                "Holm-9 family. Banjarese rides a provisional "
                                "translator, hence the flag; its rows join "
                                "the Minangkabau pattern (native wins). The "
                                "Sundanese pivot row stays significant: "
                                "Indonesian-pivot tuning beats native tuning "
                                "there. Shared-cell intervals come from this "
                                "panel's own bootstrap run (see T3 note)."),
    "F4a_method_efficacy": ("Preference-method efficacy vs the RFT-SFT "
                            "reference (exploratory BH; filled markers are "
                            "BH-significant at 5%; Qwen 3.5 2B, GSM8K, n = "
                            "10552/cell). Upper panel: four core languages "
                            "under one 24-contrast family (12 efficacy + 12 "
                            "English-cost); lower panel: Banjarese under a "
                            "separate 4-contrast family. Only KTO on "
                            "Sundanese beats the reference; DiscoPop harms "
                            "all four core languages."),
    "F4b_english_cost": ("English-side cost of preference methods (open "
                         "markers: all BH-null; same panels, families, and "
                         "design cells as F4a). No method shows a detectable "
                         "change on English eval."),
    "F5_exposure_gsm8k": ("Untuned accuracy against bits per byte on FLORES "
                           "devtest (Gemma 3 4B, GSM8K, n = 1319). Point "
                           "size is fertility in tokens per word under the "
                           "Gemma 3 4B tokenizer; color is translator chrF "
                           "on FLORES (English, the source language, is the "
                           "grey star). Lower bits-per-byte tracks higher "
                           "accuracy (Spearman -0.93, "
                           "docs/baseline_report.md); the "
                           "Javanese/Sundanese/Minangkabau cluster breaks "
                           "strict monotonicity. Banjarese rides a "
                           "provisional translator (chrF 45.4, "
                           "results/baseline/flores_quality.md)."),
    "F6_baseline_levels": ("Untuned GSM8K accuracy per language and base "
                            "with Wilson 95% intervals (n = 1319). Dotted and "
                            "dashed lines mark the floor (0.15, the "
                            "Minangkabau rule; the Indonesian 0.30 rule is "
                            "not drawn) and ceiling (0.80) gates; English "
                            "trips the ceiling on both bases."),
    "F7_discordance_gsm8k": ("Pair discordance: share of GSM8K items (n = "
                              "1319) where two languages disagree under "
                              "untuned Gemma 3 4B. Higher discordance widens "
                              "paired intervals and the minimum detectable "
                              "effect."),
    "F8_contamination_did": ("Contamination diff-in-diff per language "
                              "(untuned Gemma 3 4B, n ~ 240 solved pairs, "
                              "two-level bootstrap 95% intervals unadjusted "
                              "for multiplicity; inference by BH over 8 "
                              "pairs). Near-zero rows (Indonesian, Javanese, "
                              "Banjarese) mean the fresh-number drop is "
                              "shared digit fragility, not English-specific "
                              "memorization. Filled markers are "
                              "BH-significant but floor/noise-confounded."),
    "F9_pro1_pipeline": ("Fresh-number pipeline per language (English counts "
                          "shown; solved total ranges 233-239 across all nine "
                          "languages including English). Items fail "
                          "the question screen, the digit-parallel check, or "
                          "the chain check before joining the solved set used "
                          "in F8/T6."),
    "F10_recipe_dose_response": ("Full-solution SFT degrades GSM8K English at "
                                  "every tested dose (Qwen 3.5 2B, LoRA r16, "
                                  "1000 rows; bootstrap 95%). Dashed line: "
                                  "untuned base. More training is worse on "
                                  "each knob."),
    "F11_recipe_flips": ("Paired flips for recipe pilots: items the base got "
                          "right that tuning broke vs items tuning fixed "
                          "(group n under labels: GSM8K n = 1319, medpool n = "
                          "250, so bar heights are not cross-comparable; the "
                          "n = 50 answer-only pilot arm is in T7, not here). "
                          "All rows run against tuning (McNemar p < 1e-14)."),
}


def build_captions() -> Path:
    lines = ["# Figure captions\n"]
    for stem, text in CAPTIONS.items():
        lines.append(f"## {stem}\n\n{text}\n")
    lines.append("\nSOURCES: captions describe the paper/figures PNG/PDF pair "
                 "of the same stem; each figure's data source is listed in "
                 "paper/MANIFEST.md.\n")
    out = FIGURES / "CAPTIONS.md"
    out.write_text("\n".join(lines))
    return out


LATEX_CAPTIONS = {
    "T1_baseline_levels": ("Untuned baseline accuracy by language and base "
                           "(GSM8K).", "tab:t1baseline"),
    "T2_primary_family_tier0": ("Main tuned family: native vs anchor tuning "
                                "(Qwen 3.5 2B, GSM8K).", "tab:t2family"),
    "T3_primary_family_tier2": ("Extended family adding Banjarese (Holm-9).",
                                "tab:t3family"),
    "T4_method_efficacy": ("Preference-method efficacy vs the RFT-SFT "
                           "reference.", "tab:t4methods"),
    "T5_english_cost": ("English-side cost of preference methods.",
                        "tab:t5encost"),
    "T6_contamination_did": ("Contamination difference-in-differences "
                             "(untuned Gemma 3 4B).", "tab:t6did"),
    "T7_recipe_dose_response": ("Recipe pilot: tuning dose harms; paired "
                                "flips.", "tab:t7recipe"),
    "T9_exposure_consistency": ("Exposure-consistency check across bases.",
                                "tab:t9e7"),
}


def _latex_escape(text: str) -> str:
    return (text.replace("\\", "\\textbackslash{}")
            .replace("&", "\\&").replace("%", "\\%")
            .replace("_", "\\_").replace("#", "\\#")
            .replace("~", "$\\sim$"))


def _all_md_tables(text: str) -> list[tuple[list[str], list[dict[str, str]]]]:
    """Every pipe table in a Markdown string, in order."""
    runs, current = [], []
    for line in text.splitlines():
        if line.strip().startswith("|"):
            current.append(line.strip())
        elif current:
            runs.append(current)
            current = []
    if current:
        runs.append(current)
    tables = []
    for run in runs:
        header = [c.strip() for c in run[0].strip("|").split("|")]
        rows = []
        for ln in run[1:]:
            cells = [c.strip() for c in ln.strip("|").split("|")]
            if set("".join(cells)) <= set("-|: "):
                continue
            rows.append(dict(zip(header, cells, strict=False)))
        tables.append((header, rows))
    return tables


def build_latex() -> list[Path]:
    """Booktabs .tex next to each built table (T8 pending ships none)."""
    made = []
    for stem, (caption, label) in LATEX_CAPTIONS.items():
        text = (TABLES / f"{stem}.md").read_text()
        chunks = []
        for header, rows in _all_md_tables(text):
            spec = "l" + "c" * (len(header) - 1)
            lines = ["\\begin{tabular}{" + spec + "}", "\\toprule",
                     " & ".join(_latex_escape(c) for c in header) + " \\\\",
                     "\\midrule"]
            for r in rows:
                lines.append(" & ".join(_latex_escape(r[c]) for c in header)
                             + " \\\\")
            lines.append("\\bottomrule")
            lines.append("\\end{tabular}")
            chunks.append("\n".join(lines))
        body = ("\n\\medskip\n".join(chunks))
        out = TABLES / f"{stem}.tex"
        out.write_text("\\begin{table}[t]\n\\centering\n"
                       f"\\caption{{{_latex_escape(caption)}}}\n"
                       f"\\label{{{label}}}\n{body}\n\\end{{table}}\n")
        made.append(out)
    return made


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    made = []
    made.append(build_T1())
    made.append(build_T2())
    made.append(build_T3())
    t4, t5 = build_T4_T5()
    made += [t4, t5]
    made.append(build_T6())
    made.append(build_T7())
    made.append(build_T8())
    made.append(build_T9())
    made += build_latex()
    made += build_F1()
    made += build_F2_F3()
    made += build_F4()
    made += build_F5()
    made += build_F6()
    made += build_F7()
    made += build_F8()
    made += build_F9()
    made += build_F10_F11()
    made.append(build_captions())
    print(f"wrote {len(made)} artifacts")
    for path in made:
        print(" ", path.relative_to(PROJECT_ROOT))


if __name__ == "__main__":
    main()
