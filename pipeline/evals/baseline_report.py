"""Assemble the baseline report from sweep exports (issue #127).

Reads one export.json per base cell under the sweep log root, optionally
labels response language from the cell logs, joins covariate JSONs, and
writes versioned tables, figures, and provenance. Missing cells warn loudly
and are skipped so partial sweeps still produce a report.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.evals.run_cells import cell_log_dir, newest_log  # noqa: E402
from src.analysis import baseline as base  # noqa: E402
from src.analysis import report as rep  # noqa: E402
from src.utils.registry import expand_matrix, load_entry, load_series  # noqa: E402


def _load_json(path: Path) -> Any:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _attach_fidelity(
    samples: list[dict[str, Any]], log_path: str, lid_model: str
) -> None:
    """Label each sample in place from its logged completion (GlotLID)."""
    from inspect_ai.log import read_eval_log

    from pipeline.datagenerator.gate import FastTextLid

    log = read_eval_log(log_path)
    completions = [
        (str((s.metadata or {}).get("source_id", s.id)),
         s.output.completion if s.output else "")
        for s in (log.samples or [])
    ]
    lid = FastTextLid(lid_model)
    labels = dict(
        zip([key for key, _ in completions],
            [label for label, _ in lid.label([text for _, text in completions])],
            strict=True)
    )
    for sample in samples:
        key = str(sample.get("source_id"))
        if key in labels:
            sample["lid_label"] = labels[key]


def _gate_quality(repo: str = "sanggusti/gsm8k-gate-reports") -> dict[str, float]:
    """Per-language translator chrF++ (0-1) from the published step-0 verdicts."""
    import json

    from huggingface_hub import hf_hub_download

    path = hf_hub_download(repo, "admission-step0.json", repo_type="dataset")
    with open(path, encoding="utf-8") as handle:
        verdicts = json.load(handle)["verdicts"]
    quality = {
        lang: float(row["adapt_chrf"]) / 100.0 for lang, row in verdicts.items()
    }
    quality["en"] = 1.0  # source language: no translation, perfect by construction
    return quality


def _mgsm_flags(dataset_repo: str) -> dict[str, bool]:
    """Map source id to the mgsm_subset flag from the published test split."""
    from datasets import load_dataset

    split = load_dataset(dataset_repo, split="test")
    return {str(row["id"]): bool(row["mgsm_subset"]) for row in split}


def main(argv: list[str] | None = None) -> dict[str, Any]:

    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env", override=False)
    parser = argparse.ArgumentParser(description="Assemble the baseline report.")
    parser.add_argument("--log-root", default="logs")
    parser.add_argument("--series", default="s01_language_medium")
    parser.add_argument("--output-dir", default="results/baseline")
    parser.add_argument("--condition", default="base")
    parser.add_argument("--base-role", default="primary")
    parser.add_argument("--replicate", type=int, default=0)
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=47)
    parser.add_argument("--lid-model", default=None)
    parser.add_argument("--covariates-dir", default=None)
    parser.add_argument("--with-mgsm", action="store_true")
    parser.add_argument("--flores-quality", action="store_true",
                        help="score calibration translations vs FLORES refs")
    args = parser.parse_args(argv)

    series = load_series(args.series)
    language_order = list(series["languages"])
    out = Path(args.output_dir)
    cells: dict[tuple[str, str], list[dict[str, Any]]] = {}
    log_files: list[str] = []
    missing: list[str] = []
    for cell in expand_matrix(series):
        if not (
            cell["condition"] == args.condition
            and cell["base_role"] == args.base_role
            and cell["replicate"] == args.replicate
            and cell["eval_variant"] is None
        ):
            continue
        key = (cell["benchmark"], cell["eval_language"])
        if key in cells:
            continue
        log_dir = cell_log_dir(args.log_root, series["series"], cell)
        export_path = Path(log_dir) / "export.json"
        if not export_path.exists():
            missing.append(log_dir)
            continue
        samples = _load_json(export_path)["samples"]
        log_path = newest_log(log_dir)
        if args.lid_model:
            _attach_fidelity(samples, log_path, args.lid_model)
        cells[key] = samples
        log_files.append(log_path)
    if missing:
        print(f"warning: {len(missing)} cells missing export.json; skipped:")
        for name in missing:
            print(f"  {name}")
    if not cells:
        raise ValueError("no base cells found under the log root")
    analysis = series.get("analysis", {}) or {}
    floor = dict((analysis.get("floor") or {}).get("gsm8k", {}) or {})
    ceiling_en = float((analysis.get("ceiling") or {}).get("en", 0.80))
    fertility: dict[str, float] = {}
    exposure: dict[str, float] = {}
    if args.covariates_dir:
        cov = Path(args.covariates_dir)
        fert = _load_json(cov / "fertility.json")
        for lang in language_order:
            if lang in fert and args.base_role in fert[lang]:
                fertility[lang] = float(fert[lang][args.base_role]["tokens_per_word"])
        bits_path = cov / "bits_per_byte.json"
        if bits_path.exists():
            bits = _load_json(bits_path)
            for lang in language_order:
                if lang in bits and args.base_role in bits[lang]:
                    exposure[lang] = float(
                        bits[lang][args.base_role]["flores"]["bits_per_byte"])
    artifacts = base.write_report(
        cells, language_order, out, floor=floor or None, ceiling_en=ceiling_en,
        fertility=fertility or None, exposure=exposure or None,
        quality=_gate_quality(),
        target_codes={
            lang: load_entry("language", lang)["flores_code"] for lang in language_order
        },
        language_tiers={
            lang: int((series.get("tiers", {}).get("languages", {}) or {}).get(lang, 0))
            for lang in language_order
        },
        model_label=f"{args.base_role} base",
        n_draws=args.draws, seed=args.seed,
    )
    if args.with_mgsm and ("gsm8k", "en") in cells:
        flags = _mgsm_flags("sanggusti/gsm8k-en")
        samples = cells[("gsm8k", "en")]
        scorer = base.primary_scorer(samples)
        values, subset = [], []
        for sample in samples:
            value = base.to_correct((sample.get("scores") or {}).get(scorer))
            key = str(sample.get("source_id"))
            if value is not None and key in flags:
                values.append(value)
                subset.append(flags[key])
        check = base.mgsm_check(values, subset, args.draws, args.seed)
        rows = [
            {"split": "full test", "accuracy": round(check["full"], 4),
             "lo95": round(check["full_lo"], 4), "hi95": round(check["full_hi"], 4),
             "n": int(check["n_full"])},
            {"split": "mgsm subset", "accuracy": round(check["subset"], 4),
             "lo95": round(check["subset_lo"], 4), "hi95": round(check["subset_hi"], 4),
             "n": int(check["n_subset"])},
        ]
        (out / "mgsm.md").write_text(rep.render_markdown_table(
            rows, ["split", "accuracy", "lo95", "hi95", "n"]), encoding="utf-8")
        artifacts["tables"]["mgsm"] = "mgsm.md"
    if args.flores_quality:
        from datasets import load_dataset

        from pipeline.covariates._common import flores_sentences
        from pipeline.covariates.similarity import chrf_plusplus

        ind_refs = flores_sentences("facebook/flores", "ind_Latn", "devtest")
        adapt, ind = {}, {}
        for lang in ("id", "jv", "su", "min", "ace", "ban", "bjn", "bug"):
            code = load_entry("language", lang)["flores_code"]
            refs = flores_sentences("facebook/flores", code, "devtest")
            rows = load_dataset(f"sanggusti/flores200-calibration-{lang}", split="train")
            by_pos = {int(str(r["source_id"]).rsplit(":", 1)[-1]): str(r["translated_text"])
                      for r in rows}
            assert len(by_pos) == 1012 and set(by_pos) == set(range(1012)), lang
            adapt[lang] = [chrf_plusplus(by_pos[i], refs[i]) for i in range(1012)]
            ind[lang] = [chrf_plusplus(by_pos[i], ind_refs[i]) for i in range(1012)]
        table = base.flores_table(adapt, ind)
        for row in table:
            if row["language"] == "id":
                row["leakage"] = "n/a"  # target ref IS the Indonesian ref
        (out / "flores_quality.md").write_text(rep.render_markdown_table(
            table, ["language", "n", "adapt_median", "adapt_mean",
                    "ind_median", "floor", "leakage"]), encoding="utf-8")
        artifacts["tables"]["flores_quality"] = "flores_quality.md"
    (out / "provenance.json").write_text(
        json.dumps(base.provenance(log_files), indent=2), encoding="utf-8")
    print(f"wrote {len(artifacts['tables'])} tables, "
          f"{len(artifacts['figures'])} figures to {out}")
    return artifacts


if __name__ == "__main__":
    main()
