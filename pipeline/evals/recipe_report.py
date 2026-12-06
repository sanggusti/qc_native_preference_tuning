"""Assemble the SFT recipe report from pilot and probe logs (refs #182).

Reads the newest eval log per pilot/dev/base cell, computes paired flips
against the base, completion-format shares, and cost, then writes versioned
tables, figures, and provenance. Mirrors baseline_report.py; missing cells
warn loudly and are skipped so partial evidence still produces a report.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.evals.run_cells import newest_log  # noqa: E402
from src.analysis import baseline as base  # noqa: E402
from src.analysis import report as rep  # noqa: E402
from src.analysis.inference import (  # noqa: E402
    item_bootstrap,
    mcnemar_exact,
    wilson_interval,
)
from src.analysis.logs import to_correct  # noqa: E402

# (key, label, group, log dir under the log root, scorer)
CELLS: list[tuple[str, str, str, str, str]] = [
    ("base-en", "base en", "base", "probe-qwen35-2b/gsm8k/en", "match"),
    ("a-en-r1", "A en r1 3ep", "solution-sft", "s01a_language_medium/gsm8k/en/native/primary-r1", "match"),
    ("a-en-1ep", "A en 1ep (dev)", "deviation", "dev/gsm8k/en/epoch1-r1", "match"),
    ("a-en-lr5e5", "A en lr5e5 (dev)", "deviation", "dev/gsm8k/en/lr5e5-r1", "match"),
    ("b-en-r1", "B en r1 (n=50)", "bare-target", "s01m_language_medium/gsm8k/en/native/primary-r1", "match"),
    ("base-id", "base id", "base", "probe-qwen35-2b/gsm8k/id", "match"),
    ("a-id-r1", "A id r1 3ep", "solution-sft", "s01a_language_medium/gsm8k/id/native/primary-r1", "match"),
    ("a-id-en", "A id->en regr", "solution-sft", "s01a_language_medium/gsm8k/en/regression/primary-r1", "match"),
    ("med-base", "medpool base", "base", "s01m_language_medium/medpool/en/base/primary-r0", "choice"),
    ("med-r1", "medpool r1", "bare-target", "s01m_language_medium/medpool/en/native/primary-r1", "choice"),
    ("med-r2", "medpool r2", "bare-target", "s01m_language_medium/medpool/en/native/primary-r2", "choice"),
]

_ANSWER_MARKER = re.compile(r"ANSWER\s*:\s*\[?(?:[A-D]|\d)", re.IGNORECASE)
_HASH_MARKER = re.compile(r"####")
_BARE_NUMBER = re.compile(r"\A\s*[\d][\d.,]*\s*\Z")


def classify_format(completion: str) -> str:
    """Output convention of one completion (mechanism exhibit)."""
    text = completion or ""
    if _ANSWER_MARKER.search(text):
        return "ANSWER:"
    if _HASH_MARKER.search(text):
        return "####"
    if _BARE_NUMBER.match(text):
        return "bare-number"
    return "other"


def summarize_values(values: list[float], n_draws: int = 10000, seed: int = 47) -> dict[str, Any]:
    """Accuracy with item-bootstrap and Wilson 95% intervals."""
    boot = item_bootstrap(values, n_draws=n_draws, seed=seed)
    low, high = wilson_interval(int(sum(values)), len(values))
    return {
        "n": len(values),
        "k": int(sum(values)),
        "accuracy": boot["estimate"],
        "boot_lo": boot["lo"],
        "boot_hi": boot["hi"],
        "wilson_lo": low,
        "wilson_hi": high,
    }


def paired_flips(
    base: dict[str, float], tuned: dict[str, float]
) -> dict[str, Any]:
    """Paired flip counts plus the McNemar exact p-value vs no change."""
    common = [key for key in base if key in tuned]
    b_c_f_w = sum(1 for k in common if base[k] == 1.0 and tuned[k] == 0.0)
    b_w_f_c = sum(1 for k in common if base[k] == 0.0 and tuned[k] == 1.0)
    return {
        "n": len(common),
        "base_right_ft_wrong": b_c_f_w,
        "base_wrong_ft_right": b_w_f_c,
        "same": len(common) - b_c_f_w - b_w_f_c,
        "mcnemar_p": mcnemar_exact(b_c_f_w, b_w_f_c),
    }


def cell_from_samples(
    samples: list[dict[str, Any]], n_draws: int = 10000, seed: int = 47
) -> dict[str, Any]:
    """Pure cell summary from [{id, score, completion}] rows."""
    values = [row["score"] for row in samples]
    by_id = {str(row["id"]): float(row["score"]) for row in samples}
    return {
        **summarize_values(values, n_draws=n_draws, seed=seed),
        "by_id": by_id,
        "formats": dict(Counter(classify_format(row.get("completion") or "") for row in samples)),
    }


def load_cell(log_root: str | Path, log_dir: str, scorer: str) -> tuple[dict[str, Any], str]:
    """Newest eval log in a cell dir as summary rows plus the log path."""
    from inspect_ai.log import read_eval_log

    path = newest_log(str(Path(log_root) / log_dir))
    log = read_eval_log(path)
    rows = []
    for sample in log.samples or []:
        value = to_correct((sample.scores or {}).get(scorer).value)
        if value is None:
            continue
        rows.append(
            {
                "id": str((sample.metadata or {}).get("source_id", sample.id)),
                "score": float(value),
                "completion": sample.output.completion if sample.output else "",
            }
        )
    return {"rows": rows, "model": str(log.eval.model), "path": path}, path


def flip_bar_plot(
    labels: list[str], gained: list[int], lost: list[int], path: str | Path, title: str
) -> Path:
    """Grouped gained-vs-lost bars (base-wrong->right vs base-right->wrong)."""
    import matplotlib.pyplot as plt
    import numpy as np

    positions = np.arange(len(labels))
    _, ax = plt.subplots(figsize=(7, max(2.5, 0.7 * len(labels) + 1)))
    width = 0.38
    ax.barh(positions - width / 2, lost, width, label="base right → tuned wrong", color="#c0392b")
    ax.barh(positions + width / 2, gained, width, label="base wrong → tuned right", color="#27ae60")
    ax.set_yticks(positions)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("items")
    ax.set_title(title)
    ax.legend(loc="lower right", fontsize=8)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    return out


def format_share_plot(
    labels: list[str], shares: list[dict[str, float]], path: str | Path, title: str
) -> Path:
    """Stacked output-convention shares per run."""
    import matplotlib.pyplot as plt
    import numpy as np

    order = ["ANSWER:", "####", "bare-number", "other"]
    colors = {"ANSWER:": "#2c3e50", "####": "#2980b9", "bare-number": "#e67e22", "other": "#bdc3c7"}
    positions = np.arange(len(labels))
    _, ax = plt.subplots(figsize=(7, max(2.5, 0.7 * len(labels) + 1)))
    left = np.zeros(len(labels))
    for name in order:
        widths = np.array([share.get(name, 0.0) for share in shares])
        ax.barh(positions, widths, left=left, label=name, color=colors[name])
        left = left + widths
    ax.set_yticks(positions)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("share of completions")
    ax.set_xlim(0, 1)
    ax.set_title(title)
    ax.legend(loc="lower right", fontsize=8)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    return out


def cost_table(spend_path: str | Path = "data/modal_spend.json") -> list[dict[str, Any]]:
    """Modal spend rows touching the recipe program (finetunes, probes, evals)."""
    with open(spend_path, encoding="utf-8") as handle:
        ledger = json.load(handle)
    entries = ledger.get("entries", ledger if isinstance(ledger, list) else [])
    rows = []
    for entry in entries:
        job = str(entry.get("job", ""))
        if job.startswith(("sft-", "eval-")) or "solutions" in job:
            rows.append(
                {
                    "date": str(entry.get("date", ""))[:10],
                    "job": job,
                    "gpu": entry.get("gpu", ""),
                    "seconds": int(entry.get("seconds", 0)),
                    "usd": round(float(entry.get("usd", 0.0)), 4),
                }
            )
    total = round(sum(row["usd"] for row in rows), 4)
    rows.append({"date": "", "job": "TOTAL (recipe program)", "gpu": "", "seconds": "", "usd": total})
    return rows


def main(argv: list[str] | None = None) -> dict[str, Any]:
    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env", override=False)
    parser = argparse.ArgumentParser(description="Assemble the SFT recipe report.")
    parser.add_argument("--log-root", default="logs")
    parser.add_argument("--output-dir", default="results/recipe")
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=47)
    args = parser.parse_args(argv)

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    cells: dict[str, dict[str, Any]] = {}
    log_files: list[str] = []
    for key, label, group, log_dir, scorer in CELLS:
        try:
            loaded, path = load_cell(args.log_root, log_dir, scorer)
        except FileNotFoundError:
            print(f"WARNING: missing cell {key} ({log_dir}); skipping")
            continue
        summary = cell_from_samples(loaded["rows"], n_draws=args.draws, seed=args.seed)
        summary.update({"key": key, "label": label, "group": group, "model": loaded["model"]})
        cells[key] = summary
        log_files.append(path)

    def have(*keys: str) -> bool:
        return all(key in cells for key in keys)

    artifacts: dict[str, Any] = {"tables": {}, "figures": {}}

    table = [
        {
            "run": cells[key]["label"],
            "n": cells[key]["n"],
            "accuracy": round(cells[key]["accuracy"], 4),
            "boot95": f"[{cells[key]['boot_lo']:.3f}, {cells[key]['boot_hi']:.3f}]",
            "wilson95": f"[{cells[key]['wilson_lo']:.3f}, {cells[key]['wilson_hi']:.3f}]",
        }
        for key, _, _, _, _ in CELLS
        if key in cells
    ]
    (out / "recipe_table.md").write_text(
        rep.render_markdown_table(table, ["run", "n", "accuracy", "boot95", "wilson95"]),
        encoding="utf-8",
    )
    artifacts["tables"]["recipe"] = "recipe_table.md"

    if have("base-en", "a-en-lr5e5", "a-en-1ep", "a-en-r1"):
        order = ["base-en", "a-en-lr5e5", "a-en-1ep", "a-en-r1"]
        base.dot_interval_plot(
            [cells[key]["label"] for key in order],
            [cells[key]["accuracy"] for key in order],
            [cells[key]["boot_lo"] for key in order],
            [cells[key]["boot_hi"] for key in order],
            out / "dose-response.png",
            title="gsm8k-en accuracy by SFT dose (95% intervals)",
            reference_lines={"base": cells["base-en"]["accuracy"]},
            groups=[cells[key]["group"] for key in order],
        )
        artifacts["figures"]["dose"] = "dose-response.png"

    if have("med-base", "med-r1", "med-r2"):
        order = ["med-base", "med-r1", "med-r2"]
        base.dot_interval_plot(
            [cells[key]["label"] for key in order],
            [cells[key]["accuracy"] for key in order],
            [cells[key]["boot_lo"] for key in order],
            [cells[key]["boot_hi"] for key in order],
            out / "medpool-kill.png",
            title="medpool-en: bare-target SFT vs base (95% intervals)",
            reference_lines={"chance": 0.25, "criterion": 0.626},
            groups=[cells[key]["group"] for key in order],
        )
        artifacts["figures"]["medpool"] = "medpool-kill.png"

    if have("base-en", "a-en-r1", "base-id", "a-id-r1", "a-id-en"):
        order = ["base-en", "a-en-r1", "a-id-en", "base-id", "a-id-r1"]
        base.dot_interval_plot(
            [cells[key]["label"] for key in order],
            [cells[key]["accuracy"] for key in order],
            [cells[key]["boot_lo"] for key in order],
            [cells[key]["boot_hi"] for key in order],
            out / "pilots-by-language.png",
            title="Full-solution pilots vs base (95% intervals)",
            groups=[cells[key]["group"] for key in order],
        )
        artifacts["figures"]["pilots"] = "pilots-by-language.png"

    flip_pairs = [
        ("base-en", "a-en-r1"),
        ("base-en", "a-en-1ep"),
        ("base-en", "a-en-lr5e5"),
        ("base-en", "b-en-r1"),
        ("a-en-lr5e5", "a-en-r1"),
        ("base-id", "a-id-r1"),
        ("med-base", "med-r1"),
        ("med-base", "med-r2"),
    ]
    flip_rows = []
    for first_key, second_key in flip_pairs:
        if not have(first_key, second_key):
            continue
        flips = paired_flips(cells[first_key]["by_id"], cells[second_key]["by_id"])
        flips["comparison"] = f"{cells[first_key]['label']} vs {cells[second_key]['label']}"
        flips["base_first"] = cells[first_key]["group"] == "base"
        flip_rows.append(flips)
    if flip_rows:
        (out / "flips.md").write_text(
            rep.render_markdown_table(
                [
                    {
                        "comparison": row["comparison"],
                        "n": row["n"],
                        "first_right_second_wrong": row["base_right_ft_wrong"],
                        "first_wrong_second_right": row["base_wrong_ft_right"],
                        "mcnemar_p": f"{row['mcnemar_p']:.2g}",
                    }
                    for row in flip_rows
                ],
                ["comparison", "n", "first_right_second_wrong", "first_wrong_second_right", "mcnemar_p"],
            ),
            encoding="utf-8",
        )
        artifacts["tables"]["flips"] = "flips.md"
        base_rows = [row for row in flip_rows if row["base_first"]]
        flip_bar_plot(
            [row["comparison"] for row in base_rows],
            [row["base_wrong_ft_right"] for row in base_rows],
            [row["base_right_ft_wrong"] for row in base_rows],
            out / "flips.png",
            "Paired flips: base vs finetuned",
        )
        artifacts["figures"]["flips"] = "flips.png"

    if cells:
        labels = [cells[key]["label"] for key, _, _, _, _ in CELLS if key in cells]
        shares = [
            {name: count / cells[key]["n"] for name, count in cells[key]["formats"].items()}
            for key, _, _, _, _ in CELLS
            if key in cells
        ]
        format_share_plot(labels, shares, out / "format-shift.png", "Output-convention shares")
        artifacts["figures"]["formats"] = "format-shift.png"

    spend = cost_table()
    (out / "cost.md").write_text(
        rep.render_markdown_table(spend, ["date", "job", "gpu", "seconds", "usd"]),
        encoding="utf-8",
    )
    artifacts["tables"]["cost"] = "cost.md"
    with open(out / "provenance.json", "w", encoding="utf-8") as handle:
        json.dump(base.provenance(log_files), handle, indent=2)
    artifacts["provenance"] = "provenance.json"
    print(f"wrote {len(artifacts['tables'])} tables, {len(artifacts['figures'])} figures")
    return artifacts


if __name__ == "__main__":
    main()
