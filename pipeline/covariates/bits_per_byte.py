"""Bits per byte of each candidate base model (issue #49).

GPU job: run on Modal (see the compute skill) with the pre-flight checklist.
Measures base-model bits per byte on the same parallel sentences as fertility,
paired with a held-out slice of project items when provided.
"""

from __future__ import annotations

import math
import statistics
import sys
from pathlib import Path
from typing import Any


def _project_root_for(module_file: str | Path) -> Path:
    """Repo root for local imports; the mount dir when Modal flattens the file."""
    resolved = Path(module_file).resolve()
    return resolved.parents[2] if len(resolved.parents) > 2 else resolved.parent


PROJECT_ROOT = _project_root_for(__file__)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    import modal
except ImportError:
    modal = None  # type: ignore[assignment]

GPU = "A10G"  # 4B weights in fp32 plus single-text activations fit 24GB
TIMEOUT_SECONDS = 3600  # covers all languages x models with cold starts


def bits_per_byte(total_nll_nats: float, total_bytes: int) -> float:
    """Convert summed token NLL (nats) over total bytes to bits per byte."""
    if total_bytes <= 0:
        return 0.0
    return total_nll_nats / (total_bytes * math.log(2))


def aggregate(per_item_nll: list[float], per_item_bytes: list[int]) -> dict[str, float]:
    """Aggregate per-item NLL and byte counts into bits per byte plus spread."""
    total_nll = sum(per_item_nll)
    total_bytes = sum(per_item_bytes)
    per_item_bpb = [
        bits_per_byte(nll, nbytes)
        for nll, nbytes in zip(per_item_nll, per_item_bytes, strict=True)
    ]
    return {
        "bits_per_byte": bits_per_byte(total_nll, total_bytes),
        "stdev_per_item": statistics.pstdev(per_item_bpb) if per_item_bpb else 0.0,
        "n_items": len(per_item_nll),
        "total_bytes": total_bytes,
    }


def run_bpb(model_id: str, texts: list[str]) -> dict[str, float]:
    """Score texts under model_id and return the BPB aggregate (needs GPU env)."""
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("bits_per_byte needs the training extra: uv sync --extra training") from exc
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id).to(device)
    model.eval()
    nlls: list[float] = []
    byte_counts: list[int] = []
    with torch.no_grad():
        for text in texts:
            ids = tokenizer.encode(text, return_tensors="pt").to(device)
            outputs = model(ids, labels=ids)
            nlls.append(float(outputs.loss) * ids.numel())
            byte_counts.append(len(text.encode("utf-8")))
    return aggregate(nlls, byte_counts)


def main() -> None:

    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env", override=False)
    """Hydra entry point (deferred imports keep hydra out of Modal containers)."""
    import json

    from hydra import main as hydra_main
    from omegaconf import DictConfig, OmegaConf

    from pipeline.covariates._common import (
        flores_sentences,
        maybe_log_wandb,
        write_json,
    )
    from src.utils.registry import load_entry, load_series

    @hydra_main(version_base=None, config_path="../../configs/covariates", config_name="covariates")
    def hydra_main_fn(cfg: DictConfig) -> None:
        print("Pre-flight: GPU job, run on Modal with timeout set; outputs persist via this JSON.")
        series = load_series(cfg.series)
        codes = list(cfg.languages) if cfg.languages else list(series["languages"])
        heldout: dict[str, list[str]] = {}
        if cfg.heldout_items:
            with open(cfg.heldout_items, encoding="utf-8") as handle:
                for line in handle:
                    row = json.loads(line)
                    heldout.setdefault(row["language"], []).append(row["text"])
        results: dict[str, Any] = {
            "series": cfg.series,
            "models": OmegaConf.to_container(series["base_models"], resolve=True),
        }
        for code in codes:
            entry = load_entry("language", code)
            texts = flores_sentences(
                cfg.flores_dataset, entry["flores_code"], cfg.flores_split,
                cfg.flores_tarball_url, cfg.output_dir,
            )
            results[code] = {}
            for role, model in series["base_models"].items():
                cell: dict[str, Any] = {"flores": run_bpb(model, texts)}
                if code in heldout:
                    cell["heldout"] = run_bpb(model, heldout[code])
                results[code][role] = cell
        path = write_json(results, cfg.output_dir, "bits_per_byte.json")
        print(f"Wrote {path}")
        maybe_log_wandb(
            cfg.wandb.project, f"{cfg.wandb.run_prefix}-bits-per-byte", cfg,
            {"series": cfg.series, "languages": codes},
        )

    hydra_main_fn()


if modal is not None:
    app = modal.App(name="qc-native-preference")
    image = modal.Image.debian_slim(python_version="3.12").uv_pip_install(
        "torch==2.9.1",
        "transformers==4.56.2",
        "accelerate",
        "huggingface_hub",
        "tokenizers",
    )

    @app.function(
        image=image,
        gpu=GPU,
        timeout=TIMEOUT_SECONDS,
        secrets=[modal.Secret.from_name("huggingface")],
    )
    def score_texts(model_id: str, texts: list[str]) -> list[list[float]]:
        """Per-item [nll_nats, nbytes] under model_id (self-contained remote)."""
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForCausalLM.from_pretrained(model_id).cuda()
        model.eval()
        pairs = []
        with torch.no_grad():
            for text in texts:
                ids = tokenizer.encode(text, return_tensors="pt").cuda()
                loss = model(ids, labels=ids).loss
                pairs.append([float(loss) * ids.numel(), float(len(text.encode("utf-8")))])
        return pairs

    @app.local_entrypoint()
    def modal_main(
        series: str = "s01_language_medium",
        languages: str = "",
        max_rows: int = 0,
        output_dir: str = "data/covariates",
    ) -> None:
        """Modal CLI: uv run modal run pipeline/covariates/bits_per_byte.py [--max-rows 20]."""
        import time as _time

        from pipeline.covariates._common import flores_sentences, write_json
        from pipeline.modal_runner.budget import (
            check_budget,
            estimate_usd,
            load_rates,
            record_spend,
        )
        from src.utils.registry import load_entry, load_series

        rates = load_rates()
        check_budget(rates, estimate_usd(rates, GPU, TIMEOUT_SECONDS))
        wanted = [c for c in languages.split(",") if c] or None
        series_cfg = load_series(series)
        codes = [c for c in series_cfg["languages"] if wanted is None or c in wanted]
        jobs = []
        for code in codes:
            entry = load_entry("language", code)
            texts = flores_sentences("facebook/flores", entry["flores_code"], "devtest")
            if max_rows:
                texts = texts[:max_rows]
            for role, model in series_cfg["base_models"].items():
                jobs.append((code, role, model, texts))
        started = _time.monotonic()
        try:
            # Sequential on purpose: one container per model stays warm across
            # languages, so this burns ~1 GPU instead of fanning out to 18.
            scored = [
                score_texts.remote(model, texts) for _, _, model, texts in jobs
            ]
        finally:
            record_spend(rates, GPU, _time.monotonic() - started, "bpb-baseline")
        results: dict[str, Any] = {
            "series": series,
            "models": dict(series_cfg["base_models"]),
            "max_rows": max_rows or "full",
        }
        for (code, role, _, _), pairs in zip(jobs, scored, strict=True):
            results.setdefault(code, {})[role] = {
                "flores": aggregate(
                    [pair[0] for pair in pairs], [int(pair[1]) for pair in pairs]
                )
            }
        path = write_json(results, output_dir, "bits_per_byte.json")
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
