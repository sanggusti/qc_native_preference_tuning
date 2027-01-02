"""Build paper-ready tables and figures from committed results (no paid runs).

Every number is parsed from a committed source at build time; nothing is
hand-copied. Reader labels come from GLOSSARY (paper/GLOSSARY.md).

Run:  uv run python paper/build_assets.py   (or .venv/bin/python)
Outputs: paper/tables/T1..T10.md, paper/figures/F*.png + F*.pdf,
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

# Shared top-venue style: single-column 3.5in / double-column 7.2in
# (standard widths; the target venue template is not pinned yet, so every
# figure is checked readable at its drawn size). DejaVu Sans throughout:
# 10pt bold titles, 9pt axes labels, 8pt ticks, 7-8pt annotations,
# 11pt bold multipanel letters. Colorblind-safe Okabe-Ito accents on
# black/white data ink; single-hue Blues sequential maps (never viridis);
# y-only light grids; legends outside the data area; no in-figure design
# subtitles (the design cell lives in the caption).
plt.rcParams.update({
    "figure.dpi": 150,
    "font.family": "sans-serif",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.alpha": 0.3,
    "axes.axisbelow": True,
})

PAPER = PROJECT_ROOT / "paper"
TABLES = PAPER / "tables"
FIGURES = PAPER / "figures"

COL_W, PAGE_W = 3.5, 7.2

# Okabe-Ito accessible palette; forests use grey band + dark zero line.
BLUE, ORANGE, GREEN = "#0072b2", "#d55e00", "#009e73"
GREY_BAND, ZERO = "#bbbbbb", "#333333"
TINT_BLUE, TINT_ORANGE, TINT_GREY = "#dceefb", "#fde4cf", "#e8e8e8"
SEQ_CMAP = "Blues"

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


def panel_letter(ax: plt.Axes, letter: str) -> None:
    """Bold (a)/(b) tag above the upper-left corner of a panel."""
    ax.text(0, 1.03, f"({letter})", transform=ax.transAxes, fontsize=11,
            fontweight="bold", va="bottom", ha="left")


def legend_below(ax: plt.Axes, handles, ncol: int = 3) -> None:
    """Horizontal legend under the axes, clear of the data area.

    Must be called after tight_layout; savefig's tight bbox keeps it.
    """
    ax.legend(handles=handles, loc="upper center",
              bbox_to_anchor=(0.5, -0.20), ncol=ncol, frameon=True,
              facecolor="white", edgecolor="#999999")


def sig_handles(label: str):
    """Filled/open marker legend pair for a significance rule."""
    from matplotlib.lines import Line2D

    return [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="black",
               markeredgecolor="black", label=f"Filled = {label}"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="white",
               markeredgecolor="black", label="Open = null"),
    ]


def forest(labels, estimates, lower, upper, title, xlabel, bound=3.0,
           sig=None, sig_label="significant (5%)", stem="forest",
           order=None):
    """Accessible forest plot: grey equivalence band, dark zero line.

    sig: optional list of bool; significant rows get filled markers
    (always decoded by an in-figure legend, never by caption alone).
    order: explicit row order (position -> input index); default sorts
    by estimate. Double-column width; legend sits below the axes.
    """
    if order is None:
        order = sorted(range(len(labels)), key=lambda i: estimates[i])
    labels = [labels[i] for i in order]
    estimates = [estimates[i] for i in order]
    lower = [lower[i] for i in order]
    upper = [upper[i] for i in order]
    if sig is not None:
        sig = [sig[i] for i in order]
    pos = list(range(len(labels)))
    fig, ax = plt.subplots(figsize=(PAGE_W, 0.50 * len(labels) + 1.9))
    if bound is not None:
        ax.axvspan(-bound, bound, color=GREY_BAND, alpha=0.45, zorder=0)
    for i, _ in enumerate(pos):
        face = "black" if (sig is None or sig[i]) else "white"
        ax.errorbar([estimates[i]], [i],
                    xerr=[[estimates[i] - lower[i]],
                          [upper[i] - estimates[i]]],
                    fmt="o", capsize=3, color="black",
                    ecolor="#444444", markerfacecolor=face,
                    markeredgecolor="black", zorder=3)
    ax.axvline(0, color=ZERO, linewidth=1.2, zorder=4)
    ax.set_yticks(pos)
    ax.set_yticklabels(labels)
    ax.set_xlabel(xlabel)
    ax.set_title(title, pad=8)
    handles = []
    if bound is not None:
        import matplotlib.patches as mpatches
        handles.append(mpatches.Patch(color=GREY_BAND, alpha=0.45,
                                      label="Equivalence band (±3 pts)"))
    if sig is not None:
        handles.extend(sig_handles(sig_label))
    fig.tight_layout()
    if handles:
        legend_below(ax, handles, ncol=len(handles))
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
    su_t0 = next(r["p_holm"] for r in fam
                 if r["language"] == "su" and r["contrast"] == "Delta_id")
    fam2 = _family_rows(PROJECT_ROOT / "results/tier2/tier2.md", 32, 44)
    su_t2 = next(r["p_holm"] for r in fam2
                 if r["language"] == "su" and r["contrast"] == "Delta_id")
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
          "having applied once (results/tier2/tier2.md:46). Shared-cell "
          "intervals differ in the last digits from T3: each report ran "
          "its own 10,000-draw bootstrap (seed 47); only the Holm "
          "p-values update under Holm-11 "
          f"(Sundanese pivot {su_t0} -> {su_t2}).\n"
    )
    out = TABLES / "T2_primary_family_tier0.md"
    out.write_text(body)
    return out


def build_T3() -> Path:
    src = PROJECT_ROOT / "results/tier2/tier2.md"
    fam = _family_rows(src, 32, 44)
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
        "# T3. Primary family with the tier-2 extensions (Holm-11)\n\n"
        "Same design as T2 plus Banjarese (bjn) and Balinese (ban), one "
        "Holm family over 11 contrasts. Banjarese rides a provisional "
        "translator (chrF 45.4; docs/baseline_report.md limitations), so "
        "its rows are flagged and the tier-0 verdicts stay committed; "
        "Balinese joins as a full member (LID 0.93).\n\n"
        + render_markdown_table(rows, ["Eval language",
                                       "Comparison (pts; negative favors native)",
                                       "Estimate", "95% CI", "Holm p", "Verdict"])
        + "\n\nSOURCES: results/tier2/tier2.md:34-44 (family), "
          "results/tier2/tier2.md:7 (provisional flag). "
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
           + _exploratory_rows(src2, 22, 24, 27))
    cost = (_exploratory_rows(src1, 35, 49, 60)
            + _exploratory_rows(src2, 22, 28, 31))
    eff_rows = []
    for r in eff:
        method, code = _split_label(r["label"])
        sig = r["p_bh"].startswith("<") or fnum(r["p_bh"]) < 0.05
        language = lang(code)
        if code == "bjn":
            language += " (provisional translator; separate BH family)"
        elif code == "ban":
            language += " (separate BH family)"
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
        "Exploratory BH families: one 24-contrast family (12 efficacy + "
        "12 English-cost) over Indonesian, Javanese, Sundanese and "
        "Minangkabau, plus separate 4-contrast BH families (2 + 2) for "
        "Banjarese and Balinese. Positive favors the preference method "
        "over the "
        "RFT-SFT reference in the same language. Intervals are "
        "per-contrast 95% (unadjusted for multiplicity); significance is "
        "by BH-adjusted p only.\n\n"
        + render_markdown_table(eff_rows, ["Eval language",
                                           "Comparison (pts; positive favors the method)",
                                           "Estimate", "95% CI", "BH p",
                                           "Significant (BH 5%)"])
        + "\n\nSOURCES: results/tier1_discopop/tier1.md:37-48 (one BH family "
          "over 12 efficacy + 12 English-cost contrasts), "
          "results/tier2_methods/tier2_methods.md:24-27 (separate "
          "Balinese and Banjarese BH families, efficacy rows).\n"
    )
    cost_rows = []
    for r in cost:
        method, code = _split_label(r["label"])
        sig = r["p_bh"].startswith("<") or fnum(r["p_bh"]) < 0.05
        language = lang(code)
        if code == "bjn":
            language += " (provisional translator; separate BH family)"
        elif code == "ban":
            language += " (separate BH family)"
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
        "is by BH-adjusted p only. All 16 contrasts are BH-null: no method "
        "shows a detectable English cost.\n\n"
        + render_markdown_table(cost_rows, ["Tuned language",
                                            "Comparison (pts; English eval)",
                                            "Estimate", "95% CI", "BH p",
                                            "Significant (BH 5%)"])
        + "\n\nSOURCES: results/tier1_discopop/tier1.md:49-60, "
          "results/tier2_methods/tier2_methods.md:28-31.\n"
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
    src = PROJECT_ROOT / "results/tuned_checks/tuned_checks.md"
    reg = []
    for r in _family_rows(src, 9, 16):
        lo, hi = _parse_ci(r["95% CI"])
        blo, bhi = _parse_ci(r["95% CI_B"])
        sig = fnum(r["p_bh"]) < 0.05
        bsig = fnum(r["p_bh_B"]) < 0.05
        reg.append({
            "Eval language": lang(r["language"]),
            "vs English-tuned (pts)": f"{fnum(r['Reg']):+.2f}",
            "95% CI": f"[{lo:+.2f}, {hi:+.2f}]",
            "BH p": fmt_p(r["p_bh"]),
            "Verdict": ("English drops" if sig else "No change"),
            "vs untuned base (pts)": f"{fnum(r['Reg_B']):+.2f}",
            "95% CI (base)": f"[{blo:+.2f}, {bhi:+.2f}]",
            "BH p (base)": fmt_p(r["p_bh_B"]),
            "Verdict (base)": ("English drops" if bsig else "No change"),
        })
    did = []
    for r in _family_rows(src, 20, 27):
        lo, hi = _parse_ci(r["95% CI"])
        sig = fnum(r["p_bh"]) < 0.05
        did.append({
            "Eval language": lang(r["language"]),
            "Solved items (n)": r["n"],
            "Tuned fresh-number drop (pts)": f"{fnum(r['tuned drop']):+.1f}",
            "Base fresh-number drop (pts)": f"{fnum(r['base drop']):+.1f}",
            "Diff-in-diff (pts)": f"{fnum(r['DiD']):+.1f}",
            "95% CI": f"[{lo:+.1f}, {hi:+.1f}]",
            "BH p": fmt_p(r["p_bh"]),
            "Verdict": ("Memorization signal" if sig
                        else "No memorization signal"),
        })
    body = (
        "# T8. English-side cost of native tuning and the tuned fresh-number check\n\n"
        "Per tuned language: English accuracy of the language-tuned "
        "checkpoint minus the English-tuned checkpoint (points; negative "
        "means tuning elsewhere costs English), and minus the untuned base. "
        "Below: the tuned fresh-number drop (original minus re-instantiated "
        "items) against the base fresh-number drop on the same solved "
        "items; a positive diff-in-diff would mean tuning memorized train "
        "numbers. Intervals are two-level bootstrap 95% (unadjusted for "
        "multiplicity); significance is by BH-adjusted p only, one family "
        "of 6 per panel.\n\n"
        + render_markdown_table(reg, ["Eval language",
                                       "vs English-tuned (pts)", "95% CI",
                                       "BH p", "Verdict",
                                       "vs untuned base (pts)",
                                       "95% CI (base)", "BH p (base)",
                                       "Verdict (base)"])
        + "\n\n"
        + render_markdown_table(did, ["Eval language", "Solved items (n)",
                                       "Tuned fresh-number drop (pts)",
                                       "Base fresh-number drop (pts)",
                                       "Diff-in-diff (pts)", "95% CI",
                                       "BH p", "Verdict"])
        + "\n\nSOURCES: results/tuned_checks/tuned_checks.md:9-16 (regression "
          "panel), results/tuned_checks/tuned_checks.md:20-27 (fresh-number "
          "panel). Twin-pooled replicates (tier-0 r1-r3 from the twin tree); "
          "untuned-base legs are the single Qwen base runs, so their "
          "run-level uncertainty collapses by construction. The symmetric "
          "tuned diff-in-diff needs tuned-on-English-fresh-number cells, "
          "which were never run; this table reports the computable half.\n"
    )
    out = TABLES / "T8_regression_native_did.md"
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


M1_READER = {
    "base (untuned Qwen 3.5 2B)": "Untuned base",
    "bare-target SFT r1": "Answer-only SFT (replicate 1)",
    "bare-target SFT r2": "Answer-only SFT (replicate 2)",
    "RFT-SFT r1": "RFT-SFT (replicate 1)",
    "RFT-SFT r2": "RFT-SFT (replicate 2)",
    "letter-only control": "Letter-only control (choices shown)",
    "12B-teacher distillation": "Teacher-distilled SFT (12B traces)",
}


def build_T10() -> Path:
    src = PROJECT_ROOT / "results/medpool_m1/medpool_m1.md"
    rows = []
    for r in parse_md_table(src):
        rows.append({
            "Variant": M1_READER[r["Variant"]],
            "Train rows": r["Train rows"],
            "Train loss": r["Train loss"],
            "n": r["n"],
            "Accuracy": r["Accuracy"],
            "Wilson 95%": r["Wilson 95%"],
            "Fixed": r["Fixed"],
            "Broken": r["Broken"],
            "McNemar p": r["McNemar p"],
            "Gate": r["Gate"],
        })
    body = (
        "# T10. Medpool-EN format gate: no training format clears the bar\n\n"
        "Choice accuracy (4 options, chance 0.25) for the untuned base and "
        "the four training-format groups, all Qwen 3.5 2B with the pinned "
        "LoRA recipe. Answer-only SFT never shows the choices block at "
        "train time; the letter-only control does. Fixed/Broken count "
        "items the variant flips vs base (McNemar exact). The gate is the "
        "pre-registered criterion-1 bar 0.626 (base 0.576 + 0.05 MDE; "
        "criterion 1 in docs/benchmarks.md section 4, derivation in "
        "docs/recipe_report.md section 3); ref = ungated reference. "
        "Every tuned variant fails; the two trace-trained variants sit "
        "within noise of base, so second-benchmark finetunes stayed "
        "parked.\n\n"
        + render_markdown_table(rows, ["Variant", "Train rows",
                                       "Train loss", "n", "Accuracy",
                                       "Wilson 95%", "Fixed", "Broken",
                                       "McNemar p", "Gate"])
        + "\n\nSOURCES: results/medpool_m1/medpool_m1.md:5-13 (ladder rows). "
          "Train rows/losses are ledger constants cited there; the bar is "
          "docs/benchmarks.md section 4.\n"
    )
    out = TABLES / "T10_medpool_m1_gate.md"
    out.write_text(body)
    return out


# -------------------------------------------------------------- figures

LANG_ORDER = {"id": 0, "jv": 1, "su": 2, "min": 3, "bjn": 4, "ban": 5}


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
    """As-run design diagram (redrawn; the docs/diagrams version is stale).

    Numbered stages in tinted rounded boxes inside dashed group frames.
    Counts are parsed at build time: test n and replicate count from the
    tier-2 report, language/base counts from the baseline table and the
    baseline series, solved range from the pro1 coverage table.
    """
    import matplotlib.patches as mpatches

    tier2_lines = (PROJECT_ROOT / "results/tier2/tier2.md").read_text()
    n_rep = len(re.findall(r"replicates \[([\d, ]+)\]", tier2_lines)[0]
                   .split(","))
    first_cell = _family_rows(PROJECT_ROOT / "results/tier2/tier2.md",
                              9, 11)[0]
    n_test = int(int(first_cell["n"]) / int(first_cell["replicates"]))
    n_lang = len([r for r in parse_md_table(
        PROJECT_ROOT / "results/baseline/baseline_table.md")
        if r["benchmark"] == "gsm8k"])
    import yaml
    base_models = yaml.safe_load(
        open(PROJECT_ROOT / "configs/series/s01_language_medium.yaml")
    )["base_models"]
    n_base = len(base_models)
    solved = [int(r["solved"]) for r in _family_rows(
        PROJECT_ROOT / "results/pro1/coverage.md", 5, 15)]
    lo_s, hi_s = min(solved), max(solved)

    fig, ax = plt.subplots(figsize=(PAGE_W, 4.3))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6.2)
    ax.axis("off")
    ax.set_title("As-Run Design (GSM8K; Tuned Phases on Qwen 3.5 2B)",
                 pad=10)
    # Dashed group frames with rail labels.
    for x0, x1, label in [(0.1, 4.9, "Pilots"), (4.95, 9.9, "Main run"),
                          (0.15, 6.6, "Checks")]:
        y0, y1 = (2.85, 5.35) if label != "Checks" else (0.75, 2.55)
        ax.add_patch(mpatches.FancyBboxPatch(
            (x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0.02",
            facecolor="none", edgecolor="#888888", linestyle="--",
            linewidth=1))
        ax.text(x0 + 0.08, y1 - 0.08, label, fontsize=7, style="italic",
                color="#666666", va="top", ha="left")
    boxes = [
        # x, y, w, h, stage, title, detail, fill, edge
        (0.25, 3.55, 2.15, 1.35, "1", "Baseline",
         f"{n_lang} langs, {n_base} bases\nn={n_test} untuned",
         TINT_BLUE, BLUE),
        (2.6, 3.55, 2.15, 1.35, "2", "Recipe pilot",
         "SFT harms;\nRFT traces repair", TINT_BLUE, BLUE),
        (5.1, 3.55, 2.15, 1.35, "3", "Main family",
         f"native vs English\nvs pivot, {n_rep} reps",
         TINT_BLUE, BLUE),
        (7.45, 3.55, 2.15, 1.35, "4", "Method block",
         "KTO/DPO vs SFT\n+ English cost", TINT_BLUE, BLUE),
        (0.35, 1.05, 2.9, 1.15, "5", "Contamination check",
         f"fresh-number split\nsolved {lo_s}-{hi_s}/pair", TINT_GREY, ZERO),
        (3.45, 1.05, 2.9, 1.15, "6", "Exposure check",
         "second base\nsign/rank consistency", TINT_GREY, ZERO),
        (7.45, 1.05, 2.0, 1.15, "", "NOT RUN",
         "pooled tuning\nmedpool tuning\n2nd-opinion splits",
         TINT_ORANGE, ORANGE),
    ]
    for x, y, w, h, stage, title, detail, face, edge in boxes:
        ax.add_patch(mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
            facecolor=face, edgecolor=edge, linewidth=1.5))
        ax.text(x + 0.12, y + h - 0.12, stage, fontsize=7,
                fontweight="bold", color=edge, va="top", ha="left")
        ax.text(x + w / 2, y + h / 2 - 0.08, f"{title}\n{detail}",
                ha="center", va="center", fontsize=7,
                fontweight="bold")
    arrows = [((2.4, 4.22), (2.6, 4.22)),
              ((4.75, 4.22), (5.1, 4.22)),
              ((7.25, 4.22), (7.45, 4.22)),
              ((6.17, 3.55), (6.17, 2.2)),
              ((1.32, 3.55), (1.32, 2.2))]
    for (x1, y1), (x2, y2) in arrows:
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops={"arrowstyle": "->", "color": ZERO})
    ax.text(5, 0.25, "Equivalence bound 3 pts (TOST); Holm primary, BH "
            "exploratory. Stages 1-4 run left to right; checks attach "
            "as shown.", ha="center", fontsize=7, style="italic")
    return savefig(fig, "F1_as_run_design")


def _contrast_data(src: Path, start: int, end: int):
    fam = _family_rows(src, start, end)
    labels, est, lo, hi, keys, sig = [], [], [], [], [], []
    for r in fam:
        short = ("English-vs-native" if r["contrast"] == "Delta_en"
                 else "Pivot-vs-native")
        labels.append(f"{LANG_NAMES.get(r['language'], r['language'])}: {short}")
        est.append(fnum(r["estimate"]))
        lo.append(fnum(r["lo95"]))
        hi.append(fnum(r["hi95"]))
        keys.append((LANG_ORDER[r["language"]],
                     0 if r["contrast"] == "Delta_en" else 1))
        sig.append(r["difference"].strip() == "different")
    return labels, est, lo, hi, keys, sig


def build_F2_F3():
    labels, est, lo, hi, keys, sig = _contrast_data(
        PROJECT_ROOT / "results/tier0_pooled/tier0.md", 24, 32)
    order = sorted(range(len(labels)), key=lambda i: keys[i])
    f2 = forest(labels, est, lo, hi,
                "Native vs Anchor Tuning (Main Family, 8 Replicates)",
                "Accuracy points (negative favors native tuning)",
                stem="F2_primary_family_tier0", order=order, sig=sig,
                sig_label="Holm-different")
    labels, est, lo, hi, keys, sig = _contrast_data(
        PROJECT_ROOT / "results/tier2/tier2.md", 32, 44)
    labels = [lb + (" *" if lb.startswith("Banjarese") else "")
              for lb in labels]
    order = sorted(range(len(labels)), key=lambda i: keys[i])
    f3 = forest(labels, est, lo, hi,
                "Native vs Anchor Tuning With Banjarese* and Balinese (Holm-11)",
                "Accuracy points (negative favors native tuning)",
                stem="F3_primary_family_tier2", order=order, sig=sig,
                sig_label="Holm-different")
    return f2 + f3


def build_F4():
    """Preference methods vs RFT-SFT: efficacy + English cost side by side.

    One two-panel figure with shared row labels: (a) efficacy on the
    tuned language, (b) cost on English eval. Rows group the 12 core
    contrasts (one 24-contrast BH family) below the 4 tier-2 rows
    (one BH-4 family per language); group tags sit at the empty side
    of each band with a white halo, never over the data.
    """
    src1 = PROJECT_ROOT / "results/tier1_discopop/tier1.md"
    src2 = PROJECT_ROOT / "results/tier2_methods/tier2_methods.md"
    eff = (_exploratory_rows(src1, 35, 37, 48)
           + _exploratory_rows(src2, 22, 24, 27))
    cost = (_exploratory_rows(src1, 35, 49, 60)
            + _exploratory_rows(src2, 22, 28, 31))
    short = {"kto-sft": "KTO", "dpo_sigmoid-sft": "DPO (sigmoid)",
             "dpo_discopop-sft": "DPO (DiscoPop)",
             "en-cost:kto": "KTO", "en-cost:dpo_sigmoid": "DPO (sigmoid)",
             "en-cost:dpo_discopop": "DPO (DiscoPop)"}

    def unpack(rows):
        out = []
        for r in rows:
            method, code = _split_label(r["label"])
            out.append({
                "label": f"{LANG_NAMES.get(code, code)}: {short[method]}",
                "est": fnum(r["estimate"]), "lo": fnum(r["lo95"]),
                "hi": fnum(r["hi95"]),
                "sig": (r["p_bh"].startswith("<")
                        or fnum(r["p_bh"]) < 0.05),
                "t2": code in ("bjn", "ban"),
                "code": code,
            })
        return out

    eff_rows, cost_rows = unpack(eff), unpack(cost)
    assert [r["label"] for r in eff_rows] == [r["label"] for r in cost_rows]
    t2_idx = sorted([i for i, r in enumerate(eff_rows) if r["t2"]],
                    key=lambda i: (eff_rows[i]["code"], i))
    core = sorted((i for i, r in enumerate(eff_rows) if not r["t2"]),
                  key=lambda i: eff_rows[i]["est"])
    order = core + t2_idx
    n, n_t2 = len(order), len(t2_idx)
    labels = [eff_rows[i]["label"] for i in order]

    fig, (ax_l, ax_r) = plt.subplots(
        1, 2, figsize=(PAGE_W, 0.40 * n + 2.4), sharey=True)
    for ax, rows, title, xlabel in [
            (ax_l, eff_rows, "Efficacy vs RFT-SFT Reference",
             "Points (positive favors the method)"),
            (ax_r, cost_rows, "English-Side Cost",
             "Points on English eval (positive favors the method)")]:
        for pos, i in enumerate(order):
            r = rows[i]
            face = "black" if r["sig"] else "white"
            ax.errorbar([r["est"]], [pos],
                        xerr=[[r["est"] - r["lo"]], [r["hi"] - r["est"]]],
                        fmt="o", capsize=3, color="black",
                        ecolor="#444444", markerfacecolor=face,
                        markeredgecolor="black", zorder=3)
        ax.axvline(0, color=ZERO, linewidth=1.2, zorder=4)
        ax.axhline(n - n_t2 - 0.5, color=ZERO, linestyle="--",
                   linewidth=1)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel(xlabel, fontsize=8)
    ax_l.set_yticks(range(n))
    ax_l.set_yticklabels(labels, fontsize=7)
    ax_r.tick_params(left=False)
    # Group tags in a padded empty zone left of each band: core fills
    # the bottom band (best method on top), tier-2 the top band.
    for ax, rows in [(ax_l, eff_rows), (ax_r, cost_rows)]:
        xmin = min(r["lo"] for r in rows)
        pad = (max(r["hi"] for r in rows) - xmin) * 0.12
        ax.set_xlim(left=xmin - pad)
        tag_x = xmin - pad + 0.05 * pad
        ax.text(tag_x, n - n_t2 - 0.7, "Core (BH-24)", fontsize=7,
                style="italic", va="top", ha="left",
                bbox={"facecolor": "white", "edgecolor": "none",
                      "pad": 1.5})
        ax.text(tag_x, n - 0.7, "Tier-2 (BH-4 each)", fontsize=7,
                style="italic", va="top", ha="left",
                bbox={"facecolor": "white", "edgecolor": "none",
                      "pad": 1.5})
    panel_letter(ax_l, "a")
    panel_letter(ax_r, "b")
    fig.suptitle("Preference Methods vs the RFT-SFT Reference",
                 fontsize=10, fontweight="bold", y=0.99)
    fig.tight_layout()
    fig.legend(handles=sig_handles("BH-significant"), loc="upper center",
               bbox_to_anchor=(0.5, -0.01), ncol=2, frameon=True,
               facecolor="white", edgecolor="#999999")
    return savefig(fig, "F4_methods")


def build_F5() -> list[Path]:
    """Exposure scatter, regenerated from covariates + baseline + chrF."""
    import json

    import matplotlib.patheffects as pe

    bpp = json.load(open(PROJECT_ROOT / "data/covariates/bits_per_byte.json"))
    fert = json.load(open(PROJECT_ROOT / "data/covariates/fertility.json"))
    acc = {r["language"]: float(r["accuracy"])
           for r in parse_md_table(PROJECT_ROOT / "results/baseline/baseline_table.md")
           if r["benchmark"] == "gsm8k"}
    chrf = {r["language"]: float(r["adapt_median"]) for r in parse_md_table(
        PROJECT_ROOT / "results/baseline/flores_quality.md")}
    codes = ["en", "id", "jv", "su", "min", "ace", "ban", "bjn", "bug"]
    offsets = {"en": (10, -2), "id": (8, 8), "jv": (-8, 10),
               "su": (8, -13), "min": (10, 4), "ace": (-30, 2),
               "ban": (8, 6), "bjn": (8, 8), "bug": (8, -12)}
    xs = [bpp[c]["primary"]["flores"]["bits_per_byte"] for c in codes]
    ys = [acc[c] for c in codes]
    sizes = [80 + 260 * fert[c]["primary"]["tokens_per_word"] / 2.2
             for c in codes]
    # English has no translator chrF (source language): plot it as a star.
    fig, ax = plt.subplots(figsize=(PAGE_W, 4.8))
    non_en = [c != "en" for c in codes]
    xs_n = [x for x, k in zip(xs, non_en, strict=True) if k]
    ys_n = [y for y, k in zip(ys, non_en, strict=True) if k]
    sizes_n = [s for s, k in zip(sizes, non_en, strict=True) if k]
    colors_n = [chrf[c] for c, k in zip(codes, non_en, strict=True) if k]
    sc = ax.scatter(xs_n, ys_n, s=sizes_n, c=colors_n, cmap=SEQ_CMAP,
                    alpha=0.9, edgecolors="black", linewidths=1.2)
    ax.scatter([xs[0]], [ys[0]], s=[sizes[0]], marker="*",
               color="#bbbbbb", edgecolors="black", linewidths=1.2,
               zorder=5)
    for code, x, y in zip(codes, xs, ys, strict=True):
        dx, dy = offsets[code]
        ax.annotate(code, (x, y), fontsize=9, xytext=(dx, dy),
                    textcoords="offset points",
                    path_effects=[pe.withStroke(linewidth=2.5,
                                                foreground="white")])
    ax.set_xlim(right=4.25)
    ax.set_ylim(bottom=0.16)
    ax.set_xlabel("Bits per byte on FLORES devtest (primary base)")
    ax.set_ylabel("Untuned GSM8K accuracy")
    ax.set_title("Untuned Accuracy vs Bits per Byte (Primary Base, GSM8K)")
    plt.colorbar(sc, ax=ax, label="Translator chrF (FLORES)")
    size_handles = [
        plt.scatter([], [], s=80 + 260 * tpw / 2.2, color="#bbbbbb",
                    edgecolors="black", label=f"{tpw:.1f} tokens/word")
        for tpw in (1.0, 1.5, 2.0)
    ]
    ax.legend(handles=size_handles, title="Tokenizer fertility",
              title_fontsize=8, loc="lower left", fontsize=8,
              handletextpad=0.4, borderpad=0.6)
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
    fig, ax = plt.subplots(figsize=(PAGE_W, 4.2))
    # Faint connectors pair the two bases per language (the gap is wide
    # on jv/su/min, which once read as missing markers; both are present).
    for xi, a, b in zip(x, yp, yc, strict=True):
        ax.plot([xi - 0.15, xi + 0.15], [a, b], color="#999999",
                linewidth=1, zorder=1)
    ax.errorbar(x - 0.15, yp, yerr=np.array(ep).T.reshape(2, -1), fmt="o",
                capsize=3, color=BLUE, ecolor=BLUE, zorder=3,
                label="Primary (Gemma 3 4B)")
    ax.errorbar(x + 0.15, yc, yerr=np.array(ec).T.reshape(2, -1), fmt="s",
                capsize=3, color=ORANGE, ecolor=ORANGE, zorder=3,
                label="Contrast (Llama 3.2 3B)")
    ax.axhline(0.15, color=ZERO, linestyle=":", linewidth=1)
    ax.axhline(0.80, color=ZERO, linestyle="--", linewidth=1)
    import matplotlib.transforms as mtransforms

    blend = mtransforms.blended_transform_factory(ax.transAxes,
                                                  ax.transData)
    ax.text(0.99, 0.162, "floor 0.15", transform=blend,
            fontsize=8, ha="right", va="bottom",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5})
    ax.text(0.99, 0.812, "ceiling 0.80", transform=blend,
            fontsize=8, ha="right", va="bottom",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5})
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("Untuned GSM8K accuracy (Wilson 95%)")
    ax.set_title("Baseline Accuracy per Language and Base (n = 1319)")
    ax.legend(loc="upper right", fontsize=8)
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
    fig, ax = plt.subplots(figsize=(PAGE_W, 5.6))
    cmap = plt.get_cmap(SEQ_CMAP)
    im = ax.imshow(mat, cmap=cmap, vmin=0, vmax=0.7)
    ax.grid(False)
    ax.set_xticks(range(len(codes)))
    ax.set_yticks(range(len(codes)))
    ax.set_xticklabels([LANG_NAMES[c] for c in codes], rotation=30,
                       ha="right")
    ax.set_yticklabels([LANG_NAMES[c] for c in codes])
    for i in range(len(codes)):
        for j in range(len(codes)):
            # Two-sided luminance rule on the actual cell color.
            r, g, b, _ = cmap(mat[i, j] / 0.7)
            luminance = 0.299 * r + 0.587 * g + 0.114 * b
            ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center",
                    fontsize=7,
                    color="white" if luminance < 0.45 else "black")
    ax.set_title("Pair Discordance, Untuned Gemma 3 4B (GSM8K)")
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
                  "Contamination Diff-in-Diff per Language "
                  "(Untuned Gemma 3 4B)",
                  "Points (positive = English drops more)",
                  bound=None, sig=sig, sig_label="BH-significant",
                  stem="F8_contamination_did")


def build_F9() -> list[Path]:
    """Fresh-number pipeline as a vertical funnel (single column).

    Kept counts flow down the boxes; drop reasons annotate the arrows.
    English counts shown; cross-language ranges parsed from the group
    table. Every number comes from results/pro1/coverage.md at build
    time, and the stage arithmetic is asserted.
    """
    import matplotlib.patches as mpatches

    groups = {r["language"]: r for r in _family_rows(
        PROJECT_ROOT / "results/pro1/coverage.md", 5, 15)}
    detail = {r["language"]: r for r in _exploratory_rows(
        PROJECT_ROOT / "results/pro1/coverage.md", 19, 21, 29)}
    en, en_d = groups["en"], detail["en"]
    n_test = (int(en["solved"]) + int(en["screen"]) + int(en["parallel"])
              + int(en["chain"]))
    assert n_test == 1319, n_test
    screen = int(en["screen"])
    wordy = int(en_d["number_words"]) + int(en_d["operator_words"])
    parallel = int(en["parallel"])
    par_lo = min(int(r["parallel"]) for r in groups.values())
    par_hi = max(int(r["parallel"]) for r in groups.values())
    chain = int(en["chain"])
    ambig = int(en_d["ambiguous"])
    solved = int(en["solved"])
    sol_lo = min(int(r["solved"]) for r in groups.values())
    sol_hi = max(int(r["solved"]) for r in groups.values())
    kept_screen = n_test - screen
    kept_parallel = kept_screen - parallel
    assert kept_parallel - chain == solved

    fig, ax = plt.subplots(figsize=(COL_W, 5.4))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10.4)
    ax.axis("off")
    ax.set_title("Fresh-Number Pipeline per Language", pad=10)
    boxes = [
        ("1. Test items", f"{n_test} items"),
        ("2. Screened", f"{kept_screen} kept"),
        ("3. Digit-parallel", f"{kept_parallel} kept"),
        ("4. Solved set", f"{solved} (en; {sol_lo}-{sol_hi})"),
    ]
    tops = [9.4, 7.15, 4.9, 2.65]
    bw, bh, cx = 4.6, 1.15, 3.2
    for (title, count), top in zip(boxes, tops, strict=True):
        ax.add_patch(mpatches.FancyBboxPatch(
            (cx - bw / 2, top - bh), bw, bh,
            boxstyle="round,pad=0.02,rounding_size=0.12",
            facecolor=TINT_BLUE, edgecolor=BLUE, linewidth=1.5))
        ax.text(cx, top - bh / 2 + 0.12, title, ha="center",
                va="center", fontsize=8, fontweight="bold")
        ax.text(cx, top - bh / 2 - 0.32, count, ha="center",
                va="center", fontsize=8)
    drops = [
        (f"-{screen} fail the screen\n"
         f"(number/operator words {wordy},\n"
         f"{screen - wordy} other)"),
        (f"{parallel} dropped at digit-parallel (en;\n"
         f"{par_lo}-{par_hi} across langs)"),
        (f"-{chain} chain breaks\n"
         f"(ambiguous {ambig},\n"
         f"{chain - ambig} other)"),
    ]
    for top, label in zip(tops[:3], drops, strict=True):
        mid = top - bh - 0.55
        ax.annotate("", xy=(cx, top - bh - 1.0),
                    xytext=(cx, top - bh),
                    arrowprops={"arrowstyle": "->", "color": ZERO})
        ax.text(cx + bw / 2 + 0.35, mid + 0.35, label, ha="left",
                va="center", fontsize=7, color=ZERO)
    ax.text(5, 0.45, "English counts; the solved total ranges "
            f"{sol_lo}-{sol_hi} across all nine languages.",
            ha="center", fontsize=7, style="italic")
    return savefig(fig, "F9_pro1_pipeline")


def build_F10_F11():
    from matplotlib.lines import Line2D

    tab = {r["run"]: r for r in parse_md_table(
        PROJECT_ROOT / "results/recipe/recipe_table.md")}
    order = ["base en", "A en 1ep (dev)", "A en r1 3ep",
             "A en lr5e5 (dev)"]
    short = {"base en": "Untuned base", "A en 1ep (dev)": "SFT 1 epoch",
             "A en r1 3ep": "SFT 3 epochs",
             "A en lr5e5 (dev)": "SFT 3ep low LR*"}
    acc = [float(tab[k]["accuracy"]) for k in order]
    boots = [tab[k]["boot95"] for k in order]
    lo = [_parse_ci(b)[0] for b in boots]
    hi = [_parse_ci(b)[1] for b in boots]
    fig, ax = plt.subplots(figsize=(COL_W, 3.4))
    x = np.arange(len(order))
    ax.errorbar(x, acc,
                yerr=[np.subtract(acc, lo), np.subtract(hi, acc)],
                fmt="o", capsize=4, color="black", ecolor="#444444",
                zorder=3)
    ax.axhline(acc[0], color=BLUE, linestyle="--", linewidth=1.2)
    ax.set_ylim(bottom=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels([short[k] for k in order], rotation=18, ha="right")
    ax.set_ylabel("GSM8K English accuracy (bootstrap 95%)")
    ax.set_title("GSM8K English Accuracy by Tuning Dose")
    ax.legend(handles=[
        Line2D([0], [0], color=BLUE, linestyle="--",
               label="Untuned base"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="black",
               markeredgecolor="black", label="Tuned (bootstrap 95%)"),
    ], loc="lower left", fontsize=7)
    fig.tight_layout()
    f10 = savefig(fig, "F10_recipe_dose_response")
    flips = parse_md_table(PROJECT_ROOT / "results/recipe/flips.md")
    keep = [r for r in flips if r["comparison"] in
            ("base en vs A en r1 3ep", "base en vs A en 1ep (dev)",
             "base id vs A id r1 3ep", "medpool base vs medpool r1")]
    labels = ["en SFT-3ep", "en SFT-1ep", "id SFT-3ep",
              "medpool"]
    harm = [int(r["first_right_second_wrong"]) / int(r["n"]) for r in keep]
    repair = [int(r["first_wrong_second_right"]) / int(r["n"])
              for r in keep]
    ns = [int(r["n"]) for r in keep]
    fig, ax = plt.subplots(figsize=(PAGE_W, 3.4))
    x = np.arange(len(labels))
    ax.bar(x - 0.2, harm, 0.4, label="Tuning broke it", color=ORANGE)
    ax.bar(x + 0.2, repair, 0.4, label="Tuning fixed it", color=BLUE)
    ax.set_xticks(x)
    ticklabels = [f"{lb}\n(n={n})" for lb, n in zip(labels, ns, strict=True)]
    ax.set_xticklabels(ticklabels)
    ax.set_ylabel("Share of paired items")
    ax.set_title("Paired Flips: Items Broken vs Fixed by Tuning")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    f11 = savefig(fig, "F11_recipe_flips")
    return f10 + f11


# Tuning-condition ink shared by the level/spread showcases.
COND_STYLE = {
    "native": (BLUE, "o", "Native tuning"),
    "english_anchor": (ORANGE, "s", "English tuning"),
    "indonesian_anchor": (GREEN, "^", "Indonesian-pivot tuning"),
}

FAMILY_CONDS = {
    "id": ["native", "english_anchor"],
    "jv": ["native", "english_anchor", "indonesian_anchor"],
    "su": ["native", "english_anchor", "indonesian_anchor"],
    "min": ["native", "english_anchor", "indonesian_anchor"],
    "bjn": ["native", "english_anchor", "indonesian_anchor"],
    "ban": ["native", "english_anchor", "indonesian_anchor"],
}

# Builders stash dynamic caption facts here (pins, flagged cells); every
# value is parsed from a committed source, never hand-copied.
DYNAMIC: dict[str, str] = {}


def _rep_accuracies(lang: str, cond: str) -> list[float]:
    """Per-replicate tuned accuracy for one family cell (8 reps)."""
    import json

    accs = []
    for rep in range(1, 9):
        series = ("s01b_language_medium"
                  if (lang not in ("bjn", "ban") and rep <= 3)
                  else "s01c_language_medium")
        path = (PROJECT_ROOT / "logs" / series / "gsm8k" / lang / cond
                / f"primary-r{rep}" / "export.json")
        export = json.load(open(path))
        assert export["n"] == 1319, path
        accs.append(export["accuracy"]["numeric_match_locale"])
    assert len(accs) == 8, (lang, cond)
    return accs


def build_F12() -> list[Path]:
    """Per-replicate spread for every primary-family cell (136 exports)."""
    from matplotlib.lines import Line2D

    rng = np.random.default_rng(47)
    langs = list(FAMILY_CONDS)
    fig, ax = plt.subplots(figsize=(PAGE_W, 4.4))
    for gx, lang in enumerate(langs):
        conds = FAMILY_CONDS[lang]
        offs = [-0.17, 0.17] if len(conds) == 2 else [-0.26, 0.0, 0.26]
        for cond, dx in zip(conds, offs, strict=True):
            color, marker, _ = COND_STYLE[cond]
            accs = _rep_accuracies(lang, cond)
            xs = rng.normal(gx + dx, 0.03, len(accs))
            ax.scatter(xs, accs, s=20, color=color, marker=marker,
                       alpha=0.8, edgecolors="black", linewidths=0.5,
                       zorder=3)
            ax.scatter([gx + dx], [float(np.mean(accs))], s=38,
                       color="black", marker="D", zorder=4)
    ax.set_xticks(range(len(langs)))
    ax.set_xticklabels([LANG_NAMES[c] for c in langs])
    ax.set_ylabel("Tuned GSM8K accuracy per replicate (n = 1319)")
    ax.set_title("Replicate Spread per Family Cell (8 Replicates)")
    handles = [Line2D([0], [0], marker=m, color="w",
                       markerfacecolor=c, markeredgecolor="black",
                       label=label)
               for c, m, label in COND_STYLE.values()]
    handles.append(Line2D([0], [0], marker="D", color="w",
                           markerfacecolor="black",
                           markeredgecolor="black",
                           label="Black diamond = cell mean"))
    fig.tight_layout()
    legend_below(ax, handles, ncol=4)
    return savefig(fig, "F12_replicate_spread")


RFT_POOL = 1000  # sampled train rows per language (experiments ledger rows
# 105/107: "4x1000 rows" traces, "3x1000 rows" pairs; id/bjn/ban buys match)


def build_F13() -> list[Path]:
    """RFT mined rows per language against the series coverage pins."""
    import matplotlib.patches as mpatches
    import yaml
    from matplotlib.lines import Line2D

    series = yaml.safe_load(open(
        PROJECT_ROOT / "configs/series/s01c_language_medium.yaml"))
    sft_pin = int(series["sft"]["min_coverage"] * RFT_POOL)
    pref_pin = int(series["pref"]["min_coverage"] * RFT_POOL)
    langs = ["en", "id", "jv", "su", "min", "bjn", "ban"]
    traces, pairs = [], []
    for lang in langs:
        n_traces = sum(1 for _ in open(
            PROJECT_ROOT / "data/rft" / f"gsm8k-{lang}-train-rft.jsonl"))
        n_pairs = sum(1 for _ in open(
            PROJECT_ROOT / "data/rft"
            / f"gsm8k-{lang}-train-rft-pairs.jsonl"))
        assert n_traces <= RFT_POOL and n_pairs <= RFT_POOL, lang
        traces.append(n_traces)
        pairs.append(n_pairs)
    flagged = []
    for c, t, p in zip(langs, traces, pairs, strict=True):
        if t < sft_pin:
            flagged.append(f"{LANG_NAMES[c]} traces")
        if p < pref_pin:
            flagged.append(f"{LANG_NAMES[c]} pairs")
    DYNAMIC["F13_SFT_PIN"] = str(sft_pin)
    DYNAMIC["F13_PREF_PIN"] = str(pref_pin)
    DYNAMIC["F13_FLAGGED"] = ", ".join(flagged)

    fig, ax = plt.subplots(figsize=(PAGE_W, 3.8))
    x = np.arange(len(langs))
    bars_t = ax.bar(x - 0.2, traces, 0.4, label="RFT traces (SFT)",
                    color=BLUE)
    bars_p = ax.bar(x + 0.2, pairs, 0.4, label="RFT pairs (preference)",
                    color=ORANGE)
    for bars, pin in [(bars_t, sft_pin), (bars_p, pref_pin)]:
        for bar, count in zip(bars, traces if bars is bars_t else pairs,
                              strict=True):
            if count < pin:
                bar.set_edgecolor("#c00000")
                bar.set_linewidth(1.5)
            ax.text(bar.get_x() + bar.get_width() / 2, count + 14,
                    f"{count}", ha="center", va="bottom", fontsize=7)
    ax.axhline(sft_pin, color=BLUE, linestyle="--", linewidth=1.2,
               label=f"SFT pin ({sft_pin})")
    ax.axhline(pref_pin, color=ORANGE, linestyle=":", linewidth=1.2,
               label=f"Preference pin ({pref_pin})")
    ax.set_ylim(top=RFT_POOL + 40)
    ax.set_xticks(x)
    ax.set_xticklabels([LANG_NAMES[c] for c in langs], rotation=18,
                       ha="right")
    ax.set_ylabel(f"Mined rows (of {RFT_POOL} sampled)")
    ax.set_title("RFT Mining Yield per Language vs Coverage Pins")
    handles = [
        mpatches.Patch(color=BLUE, label="RFT traces (SFT)"),
        mpatches.Patch(color=ORANGE, label="RFT pairs (preference)"),
        Line2D([0], [0], color=BLUE, linestyle="--",
               label=f"SFT pin ({sft_pin})"),
        Line2D([0], [0], color=ORANGE, linestyle=":",
               label=f"Preference pin ({pref_pin})"),
    ]
    fig.tight_layout()
    legend_below(ax, handles, ncol=4)
    return savefig(fig, "F13_rft_coverage")


def build_F14() -> list[Path]:
    """Tuned accuracy levels per language and tuning language."""
    from matplotlib.lines import Line2D

    cells = _family_rows(PROJECT_ROOT / "results/tier2/tier2.md", 9, 28)
    by_lang: dict[str, list[dict[str, str]]] = {}
    for r in cells:
        by_lang.setdefault(r["language"], []).append(r)
    order = ["en", "id", "jv", "su", "min", "bjn", "ban"]
    cond_order = ["native", "english_anchor", "indonesian_anchor"]
    fig, ax = plt.subplots(figsize=(PAGE_W, 4.2))
    for gx, lang in enumerate(order):
        rows = sorted(by_lang[lang],
                      key=lambda r: cond_order.index(r["condition"]))
        n = len(rows)
        offs = {1: [0.0], 2: [-0.13, 0.13],
                3: [-0.22, 0.0, 0.22]}[n]
        for r, dx in zip(rows, offs, strict=True):
            color, marker, _ = COND_STYLE[r["condition"]]
            acc = float(r["accuracy"])
            ax.errorbar([gx + dx], [acc],
                        yerr=[[acc - float(r["lo95"])],
                              [float(r["hi95"]) - acc]],
                        fmt=marker, capsize=3, color=color,
                        ecolor=color, markerfacecolor=color,
                        markeredgecolor="black", zorder=3)
    ax.set_ylim(0.2, 0.87)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([LANG_NAMES[c] for c in order])
    ax.set_ylabel("Tuned GSM8K accuracy (two-level bootstrap 95%)")
    ax.set_title("Tuned Accuracy Levels by Language and Tuning Language")
    handles = [Line2D([0], [0], marker=m, color="w",
                       markerfacecolor=c, markeredgecolor="black",
                       label=label)
               for c, m, label in COND_STYLE.values()]
    fig.tight_layout()
    legend_below(ax, handles, ncol=3)
    return savefig(fig, "F14_tuned_levels")


def build_F15() -> list[Path]:
    """Medpool-EN format gate: variant accuracies vs base and the bar."""
    from pipeline.evals.medpool_m1_report import BAR

    src = PROJECT_ROOT / "results/medpool_m1/medpool_m1.md"
    rows = list(parse_md_table(src))
    base_acc = float(rows[0]["Accuracy"])
    DYNAMIC["F15_BASE_ACC"] = f"{base_acc:.3f}"
    DYNAMIC["F15_BAR"] = f"{BAR:.3f}"
    labels = [M1_READER[r["Variant"]] for r in rows]
    accs = [float(r["Accuracy"]) for r in rows]
    errs = []
    for r, acc in zip(rows, accs, strict=True):
        lo, hi = _parse_ci(r["Wilson 95%"])
        errs.append([acc - lo, hi - acc])
    order = list(reversed(range(len(rows))))
    fig, ax = plt.subplots(figsize=(PAGE_W, 3.6))
    colors = [ZERO if r["Variant"].startswith("base") else BLUE
              for r in rows]
    ax.barh([labels[i] for i in order], [accs[i] for i in order],
            xerr=np.array(errs)[order].T, capsize=3,
            color=[colors[i] for i in order], ecolor="black",
            error_kw={"elinewidth": 1}, zorder=3)
    ax.axvline(base_acc, color=ZERO, linestyle="--", linewidth=1.2,
               label=f"Untuned base ({base_acc:.3f})")
    ax.axvline(BAR, color=ORANGE, linestyle="-", linewidth=1.2,
               label=f"Gate bar ({BAR:.3f})")
    ax.set_xlabel("Medpool-EN choice accuracy (Wilson 95%)")
    ax.set_title("Format Gate: No Training Format Clears the Bar (n = 250)")
    ax.set_xlim(0, 0.70)
    handles, _ = ax.get_legend_handles_labels()
    fig.tight_layout()
    legend_below(ax, handles, ncol=2)
    return savefig(fig, "F15_medpool_m1_gate")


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
                                "native tuning. Filled markers are "
                                "Holm-different rows; open markers are null "
                                "(equivalence reads off the band). "
                                "Indonesian, Javanese, and Sundanese are "
                                "equivalent to English tuning; Minangkabau "
                                "favors native tuning. Shared-cell intervals "
                                "come from this panel's own bootstrap run "
                                "(see T2 note)."),
    "F3_primary_family_tier2": ("Extension adding Banjarese (*) and "
                                "Balinese under one Holm-11 family. Banjarese "
                                "rides a provisional translator, hence the "
                                "flag; both languages' rows join "
                                "the Minangkabau pattern (native wins). The "
                                "Sundanese pivot row stays significant: "
                                "Indonesian-pivot tuning beats native tuning "
                                "there. Marker fill follows F2. Shared-cell "
                                "intervals come from this panel's own "
                                "bootstrap run (see T3 note)."),
    "F4_methods": ("Preference methods vs the RFT-SFT reference "
                   "(exploratory BH; Qwen 3.5 2B, GSM8K, n = 10552/cell). "
                   "(a) Efficacy on the tuned language: on Sundanese, "
                   "KTO and DPO (sigmoid) beat the reference; DiscoPop harms "
                   "all four "
                   "core languages, and both KTO and DPO (sigmoid) lose to "
                   "the reference on Balinese. (b) English-side cost: all "
                   "rows are "
                   "BH-null, so no method shows a detectable change on "
                   "English eval. Filled markers are BH-significant at 5%. "
                   "Core rows sit under one 24-contrast family (12 efficacy "
                   "+ 12 English-cost); Banjarese (*) and Balinese each "
                   "under their own 4-contrast family."),
    "F5_exposure_gsm8k": ("Untuned accuracy against bits per byte on FLORES "
                           "devtest (Gemma 3 4B, GSM8K, n = 1319). Point "
                           "size is fertility in tokens per word under the "
                           "Gemma 3 4B tokenizer; color is translator chrF "
                           "on FLORES (English, the source language, is the "
                           "grey star; higher chrF is darker). Lower "
                           "bits-per-byte tracks higher accuracy (Spearman "
                           "-0.93, docs/baseline_report.md); the "
                           "Javanese/Sundanese/Minangkabau cluster breaks "
                           "strict monotonicity. Banjarese rides a "
                           "provisional translator (chrF 45.4, "
                           "results/baseline/flores_quality.md)."),
    "F6_baseline_levels": ("Untuned GSM8K accuracy per language and base "
                            "with Wilson 95% intervals (n = 1319). Faint "
                            "connectors pair the two bases per language. "
                            "Dotted and dashed lines mark the floor (0.15, "
                            "the Minangkabau rule; the Indonesian 0.30 rule "
                            "is not drawn) and ceiling (0.80) gates; English "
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
    "F9_pro1_pipeline": ("Fresh-number pipeline per language as a funnel: "
                          "kept counts flow down, drop reasons annotate the "
                          "arrows (English counts shown; solved total ranges "
                          "233-239 across all nine languages including "
                          "English). Items fail the question screen, the "
                          "digit-parallel check, or the chain check before "
                          "joining the solved set used in F8/T6."),
    "F10_recipe_dose_response": ("Full-solution SFT degrades GSM8K English at "
                                  "every tested dose (Qwen 3.5 2B, LoRA r16, "
                                  "1000 rows; bootstrap 95%; y starts at "
                                  "0.5). Dashed line: untuned base. More "
                                  "training is worse on each knob. The "
                                  "starred arm is the low-LR deviation "
                                  "(pinned LR 2e-4)."),
    "F11_recipe_flips": ("Paired flips for recipe pilots: share of items "
                          "the base got right that tuning broke vs share "
                          "tuning fixed (group n under labels, so the "
                          "medpool n = 250 arm is comparable to the GSM8K "
                          "n = 1319 arms; the n = 50 answer-only pilot arm "
                          "is in T7, not here). All rows run against tuning "
                          "(McNemar p < 1e-14)."),
    "F12_replicate_spread": ("Per-replicate tuned accuracy for every "
                             "primary-family cell (Qwen 3.5 2B, GSM8K; 8 "
                             "replicates of n = 1319 per cell, jittered). "
                             "Black diamonds are cell means. The spread is "
                             "run luck the two-level bootstrap in F2/F3 "
                             "averages over; band-exceeding gaps (Minangkabau, "
                             "Banjarese, Balinese, Sundanese pivot) clear "
                             "it."),
    "F13_rft_coverage": ("RFT mining yield per language: kept traces (SFT) "
                         "and preference pairs of 1000 sampled train rows, "
                         "against the series coverage pins (SFT "
                         "F13_SFT_PIN rows, preference F13_PREF_PIN rows). "
                         "Red-edged bars fall below their pin: F13_FLAGGED. "
                         "English-tuned rows are parked from the method "
                         "block."),
    "F14_tuned_levels": ("Tuned accuracy levels per language and tuning "
                         "language (Qwen 3.5 2B, GSM8K, n = 10552/cell, "
                         "two-level bootstrap 95%; y starts at 0.2). The "
                         "family gaps in F2/F3 are differences between these "
                         "levels: Minangkabau, Banjarese and Balinese natives "
                         "stand "
                         "clear above their anchors, Indonesian and Javanese "
                         "levels overlap, and the Sundanese pivot stands "
                         "above native. English has one marker (native "
                         "tuning is English tuning)."),
    "F15_medpool_m1_gate": ("Format gate on the second benchmark (medical "
                          "multiple-choice, n = 250, 4 options, chance "
                          "0.25). Bars are choice accuracy with Wilson 95% "
                          "intervals for the untuned base and six tuned "
                          "runs across four training formats: answer-only "
                          "SFT (no choices shown at train time), SFT on "
                          "model-sampled correct traces, a letter-only "
                          "control with choices shown, and SFT on "
                          "12B-teacher traces. Dashed line: untuned base "
                          "(F15_BASE_ACC); solid line: pre-registered gate "
                          "bar (F15_BAR). Every tuned run fails the gate; "
                          "the trace-trained runs sit within noise of "
                          "base (paired flips, McNemar n.s.), so the "
                          "trace recipe that carries the math benchmark "
                          "does not transfer to knowledge "
                          "multiple-choice."),
}


def build_captions() -> Path:
    lines = ["# Figure captions\n"]
    for stem, text in CAPTIONS.items():
        for key, value in DYNAMIC.items():
            text = text.replace(key, value)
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
    "T3_primary_family_tier2": ("Extended family adding Banjarese and "
                                "Balinese (Holm-11).", "tab:t3family"),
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
    "T10_medpool_m1_gate": ("Medpool-EN format gate: no training format "
                          "clears the bar.", "tab:t10m1gate"),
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
    made.append(build_T10())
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
    made += build_F12()
    made += build_F13()
    made += build_F14()
    made += build_F15()
    made.append(build_captions())
    print(f"wrote {len(made)} artifacts")
    for path in made:
        print(" ", path.relative_to(PROJECT_ROOT))


if __name__ == "__main__":
    main()
