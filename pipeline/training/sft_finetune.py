"""Transparent LoRA SFT backend on Modal (issue #61; every condition in S01m).

The same published rows and the pinned sft hyperparams (a mapping in series
`sft.hyperparams`, or copied field by field from the pinned AutoScientist
recommendation when the series says `from_autoscientist`), with fixed seeds
per replicate. Refuses to run while the resolved pin is null. Heavy imports
(torch, transformers, peft, trl) live inside the Modal function so tests run
without them.
"""

import json
import sys
from collections.abc import Collection
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    import modal
except ImportError:
    modal = None  # type: ignore[assignment]

from src.utils.choice_prompt import (  # noqa: E402
    render_choice_prompt,
)

REQUIRED_HYPERPARAMS = (
    "learning_rate",
    "n_epochs",
    "lora_r",
    "lora_alpha",
    "lora_dropout",
    "lora_trainable_modules",
    "batch_size",
    "train_on_inputs",
    "lr_scheduler_type",
    "min_lr_ratio",
    "scheduler_num_cycles",
    "warmup_ratio",
    "max_grad_norm",
    "weight_decay",
)


def select_seed(seeds: list[int], replicate: int) -> int:
    """Seed for replicate r is seeds[r - 1] (replicates are 1-based)."""
    if not 1 <= replicate <= len(seeds):
        raise ValueError(f"replicate {replicate} out of range for {len(seeds)} seeds")
    return seeds[replicate - 1]


def require_pinned_hyperparams(hyperparams: Any) -> dict[str, Any]:
    """Return pinned hyperparams as a plain dict; refuse when null or partial."""
    if hyperparams is None:
        raise ValueError("sft hyperparams are null; pin series sft.hyperparams first")
    fields = dict(hyperparams)
    missing = [key for key in REQUIRED_HYPERPARAMS if fields.get(key) is None]
    if missing:
        raise ValueError(f"pinned hyperparams lack required fields: {missing}")
    return fields


def resolve_sft_hyperparams(series: Any) -> dict[str, Any]:
    """Pinned hyperparams for an sft run: the sft mapping, or the managed copy."""
    pinned = series["sft"]["hyperparams"]
    if isinstance(pinned, str):
        if pinned != "from_autoscientist":
            raise ValueError(f"unknown sft.hyperparams source {pinned!r}")
        pinned = series["autoscientist"]["hyperparams"]
    return require_pinned_hyperparams(pinned)


def map_trainer_args(
    hyperparams: dict[str, Any],
    seed: int,
    max_rows: int | None = None,
    epochs: int | None = None,
    batch_size_override: int | None = None,
    learning_rate_override: float | None = None,
) -> dict[str, Any]:
    """Map pinned AutoScientist fields to plain-LoRA trainer arguments.

    A pinned batch_size of "max" is model-resolved server-side and has no
    local equivalent; it needs an explicit override, recorded as a deviation.
    learning_rate_override is deviation-only (recipe diagnostics like #208).
    """
    batch = hyperparams["batch_size"]
    if batch == "max":
        if batch_size_override is None:
            raise ValueError(
                'pinned batch_size is "max" (model-resolved); set batch_size '
                "explicitly for the sft run"
            )
        batch = batch_size_override
    lr = learning_rate_override if learning_rate_override is not None else hyperparams["learning_rate"]
    return {
        "learning_rate": float(lr),
        "num_train_epochs": float(epochs if epochs is not None else hyperparams["n_epochs"]),
        "per_device_train_batch_size": int(batch),
        "lora_r": int(hyperparams["lora_r"]),
        "lora_alpha": int(hyperparams["lora_alpha"]),
        "lora_dropout": float(hyperparams["lora_dropout"]),
        "lora_trainable_modules": str(hyperparams["lora_trainable_modules"]),
        "lr_scheduler_type": str(hyperparams["lr_scheduler_type"]),
        "min_lr_ratio": float(hyperparams["min_lr_ratio"]),
        "scheduler_num_cycles": float(hyperparams["scheduler_num_cycles"]),
        "warmup_ratio": float(hyperparams["warmup_ratio"]),
        "max_grad_norm": float(hyperparams["max_grad_norm"]),
        "weight_decay": float(hyperparams["weight_decay"]),
        "train_on_inputs": bool(hyperparams["train_on_inputs"]),
        "seed": seed,
        "max_rows": max_rows,
    }


def parse_target_modules(spec: str) -> str | list[str]:
    """PEFT target modules from the pinned spec (all-linear or comma list)."""
    return spec if spec == "all-linear" else [part.strip() for part in spec.split(",")]


def warmup_steps_for(warmup_ratio: float, n_rows: int, batch_size: int, epochs: float) -> int:
    """Warmup steps from the pinned ratio (transformers 5.x keeps steps only).

    Single-device, no gradient accumulation: total steps are ceil(rows / batch)
    per epoch. The ratio stays the pinned series constant; this is its mechanical
    image at runtime row counts (issue #192).
    """
    import math

    total = math.ceil(n_rows / batch_size) * epochs
    return max(0, int(warmup_ratio * total))


def scheduler_deviations(args: dict[str, Any]) -> list[str]:
    """Pinned scheduler fields HF TrainingArguments cannot express."""
    deviations = []
    if args["scheduler_num_cycles"] != 0.5:
        deviations.append(
            f"scheduler_num_cycles={args['scheduler_num_cycles']} unsupported; HF cosine uses 0.5"
        )
    if args["min_lr_ratio"] != 0.0:
        deviations.append(
            f"min_lr_ratio={args['min_lr_ratio']} unsupported; HF cosine decays to 0"
        )
    return deviations


def format_example(
    instruction: str,
    question: str,
    target: str,
    choices: list[str] | None = None,
) -> str:
    """SFT text: translated instruction and question, then the target.

    Choice rows render the options block exactly like the eval prompt;
    training without it repeats the S01m collapse.
    """
    if choices is None:
        return f"{instruction}\n\n{question}\n\n{target}"
    return f"{render_choice_prompt(instruction, question, choices)}\n\n{target}"


def format_sft_example(example: dict[str, Any]) -> str:
    """One train row as SFT text (TRL 1.x calls formatting_func per example)."""
    choices = example.get("choices")
    return format_example(
        str(example["instruction"]),
        str(example["question"]),
        str(example["target"]),
        [str(text) for text in choices] if choices else None,
    )


def format_sft_solution(example: dict[str, Any]) -> str:
    """One train row as question->full-solution SFT text (approach A)."""
    choices = example.get("choices")
    return format_example(
        str(example["instruction"]),
        str(example["question"]),
        str(example["answer"]),
        [str(text) for text in choices] if choices else None,
    )


def validate_coverage_floor(
    min_coverage: float, deviation: bool, pin: float = 1.0
) -> float:
    """Coverage floor both gates enforce (CLI pre-submit and remote).

    The floor may not go below the series pin without a deviation note
    (matrix cells train at the pin; going under it is a diagnostic act).
    A non-positive floor would admit an empty train set, so (0, 1] is
    enforced, never assumed.
    """
    floor = float(min_coverage)
    if not 0.0 < floor <= 1.0:
        raise ValueError(f"min_coverage must be in (0, 1], got {floor}")
    if floor < pin and not deviation:
        raise ValueError(
            f"min_coverage {floor} below the series pin {pin} needs "
            "deviation_note (matrix cells train at the pin)"
        )
    return floor


def check_solutions_coverage(
    train_ids: list[str], available: Collection[str], min_coverage: float = 1.0
) -> float:
    """Refuse a sidecar below the coverage floor; return the coverage.

    Translated sidecars keep the 1.0 default (never trim). RFT sidecars
    are partial by construction (mined traces only), so RFT pilots pass
    an explicit floor and train on the covered subset.
    """
    missing = [row_id for row_id in train_ids if row_id not in available]
    coverage = (len(train_ids) - len(missing)) / len(train_ids) if train_ids else 0.0
    if coverage < min_coverage:
        raise ValueError(
            f"sidecar covers {coverage:.3f} of train ids ({len(missing)} missing, "
            f"e.g. {missing[:5]}), below min_coverage {min_coverage}"
        )
    return coverage


def check_solutions_language(train_language: str, solution_languages: list[str]) -> None:
    """Refuse a sidecar whose rows are not all in the train language.

    GSM8K ids are identical across languages, so id coverage cannot catch
    joining jv rows with an id sidecar; the sidecar language column can.
    """
    wrong = sorted({language for language in solution_languages if language != train_language})
    if wrong:
        raise ValueError(
            f"solutions sidecar mixes languages {wrong}, expected {train_language!r}"
        )


def solutions_coverage_gaps(train_ids: list[str], solution_ids: list[str]) -> list[str]:
    """Train ids missing from the sidecar (empty means full coverage)."""
    available = set(solution_ids)
    return [row_id for row_id in train_ids if row_id not in available]


def resolve_train_repo(naming_template: str, benchmark: str, language: str) -> str:
    """Format the series naming template (stages prefer the planner-derived job field)."""
    return naming_template.format(benchmark=benchmark, language=language)


def resolve_solutions_repo(
    explicit: str | None,
    train_dataset: str,
    use_solutions: bool,
    suffix: str = "-solutions",
) -> str | None:
    """Sidecar repo for question->solution training (explicit flag wins).

    A series with sft.solutions=true defaults to {train_dataset} plus the
    series suffix ("-solutions" for translated traces, "-rft" for native
    mined traces in S01b); anything else trains question->target.
    """
    if explicit:
        return explicit
    if use_solutions:
        return f"{train_dataset}{suffix}"
    return None


def run_name_for(benchmark: str, language: str, base: str, replicate: int) -> str:
    """wandb run name from the train identity plus the sft backend marker."""
    return f"finetune-{benchmark}-{language}-{base}-r{replicate}-sft"


def check_backend_slug(hub_model_id: str, slug: str) -> None:
    """Warn when the Hub id lacks the backend slug (planner should provide it)."""
    if slug and slug not in hub_model_id:
        print(f"warning: hub_model_id {hub_model_id} lacks the backend slug {slug!r}")


def require_deviation_hub_id(hub_model_id: str | None) -> str:
    """Deviation Hub id, prefix-enforced so probes never pollute matrix names."""
    if not hub_model_id or not hub_model_id.startswith("sanggusti/dev-"):
        raise ValueError(
            f"deviation runs must push to sanggusti/dev-*, got {hub_model_id!r}"
        )
    return hub_model_id


def write_call_handle(output_dir: str | Path, key: str, payload: dict[str, Any]) -> Path:
    """Persist the spawned Modal call id so a crash cannot orphan the job.

    Called immediately after spawn(), before the blocking get(): the
    operator resumes the harvest with resume_call_id=<call_id>.
    """
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{key}.json"
    path.write_text(
        json.dumps(
            {**payload, "handle_key": key, "written_at": datetime.now(timezone.utc).isoformat()},
            indent=2,
        ),
        encoding="utf-8",
    )
    return path


def get_with_spend(call: Any, record_fn: Any) -> Any:
    """Block on a Modal call, reporting elapsed wall time even on failure.

    The finally block keeps crashed jobs in the spend ledger the cap
    enforces; a later resume records its own wait, so the ledger stays
    additive across the crash.
    """
    import time as _time

    started = _time.monotonic()
    try:
        return call.get()
    finally:
        record_fn(_time.monotonic() - started)


if modal is not None:
    app = modal.App(name="qc-native-preference")
    sft_image = modal.Image.debian_slim(python_version="3.12").uv_pip_install(
        "torch==2.9.1",
        # 5.16.1 is verified qwen3_5-capable (issue #190); 4.56.2 cannot load
        # the checkpoint and it ships no remote code.
        "transformers==5.16.1",
        "accelerate",
        "peft>=0.11.0",
        # Pinned to the smoke-validated API (issue #194); unbounded trl drifted
        # formatting_func from batched to per-example under this code.
        "trl==1.19.0",
        "datasets>=2.16.0",
        "pyarrow>=14.0.0",
        "huggingface_hub",
        "wandb",
        "pyyaml",
    ).env(
        # Reclaims fragmentation margin for long-batch draws at the pinned
        # batch size (OOM log: 2.14 GiB reserved-but-unallocated).
        # Allocator behavior only, no math change (2026-12-14: bjn sft
        # r2/r3 OOM deterministically at pin; r1 passed). Placed after pip
        # so the pip layers keep their cache.
        {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    ).add_local_dir(
        # The remote imports this module file, so every top-level local
        # import must resolve in the container (2026-12-31: missing src
        # mount crash-looped train_lora at startup). Mounted at startup,
        # not baked, so deploys stay fast. See the guard test.
        PROJECT_ROOT / "src" / "utils",
        "/root/src/utils",
        ignore=["__pycache__", "*.pyc"],
    )

    @app.function(
        image=sft_image,
        gpu="A100",
        timeout=7200,
        secrets=[modal.Secret.from_name("huggingface"), modal.Secret.from_name("wandb")],
    )
    def train_lora(job: dict[str, Any]) -> dict[str, Any]:
        """Train one LoRA adapter with fixed seeds; returns run metadata."""
        import torch
        from datasets import load_dataset
        from peft import LoraConfig
        from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
        from trl import SFTTrainer

        args = job["trainer_args"]
        torch.manual_seed(args["seed"])
        model_id = job["base_model"]
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch.bfloat16, trust_remote_code=True
        )
        rows = load_dataset(job["train_repo"], split="train")
        if args["max_rows"] is not None:
            rows = rows.select(range(min(args["max_rows"], len(rows))))
        solutions_coverage: float | None = None
        if job.get("solutions_repo"):
            sol_rows = load_dataset(job["solutions_repo"], split="train")
            solutions = {str(row["id"]): str(row["answer"]) for row in sol_rows}
            solutions_coverage = check_solutions_coverage(
                [str(row["id"]) for row in rows], solutions,
                validate_coverage_floor(
                    float(job.get("min_coverage", 1.0)),
                    bool(job.get("deviation", False)),
                    float(job.get("min_coverage_pin", 1.0)),
                ),
            )
            check_solutions_language(
                job["train_language"], [str(row["language"]) for row in sol_rows]
            )
            if solutions_coverage < 1.0:
                n_before = len(rows)
                rows = rows.filter(lambda row: str(row["id"]) in solutions)
                print(
                    f"partial sidecar: training on {len(rows)}/{n_before} "
                    f"covered rows (coverage {solutions_coverage:.3f})"
                )
            rows = rows.map(lambda row: {"answer": solutions[str(row["id"])]})
            print(f"training question->solution on {len(rows)} joined rows")
        else:
            print("training question->target (no solutions_repo; approach B)")

        def formatting_func(example: dict[str, Any]) -> str:
            if job.get("solutions_repo"):
                return format_sft_solution(example)
            return format_sft_example(example)

        peft_config = LoraConfig(
            r=args["lora_r"],
            lora_alpha=args["lora_alpha"],
            lora_dropout=args["lora_dropout"],
            target_modules=parse_target_modules(args["lora_trainable_modules"]),
            task_type="CAUSAL_LM",
        )
        training_args = TrainingArguments(
            output_dir="/tmp/sft",
            learning_rate=args["learning_rate"],
            num_train_epochs=args["num_train_epochs"],
            per_device_train_batch_size=args["per_device_train_batch_size"],
            lr_scheduler_type=args["lr_scheduler_type"],
            warmup_steps=warmup_steps_for(
                args["warmup_ratio"],
                len(rows),
                args["per_device_train_batch_size"],
                args["num_train_epochs"],
            ),
            weight_decay=args["weight_decay"],
            max_grad_norm=args["max_grad_norm"],
            seed=args["seed"],
            report_to=["wandb"],
            run_name=job["wandb_run"],
            logging_steps=10,
            save_strategy="no",
        )
        trainer = SFTTrainer(
            model=model,
            train_dataset=rows,
            formatting_func=formatting_func,
            args=training_args,
            peft_config=peft_config,
        )
        stats = trainer.train()
        tokens_seen = sum(len(tokenizer.encode(text)) for text in rows["question"][:1000])
        adapter_dir = "/tmp/sft-adapter"
        trainer.model.save_pretrained(adapter_dir)
        merged = trainer.model.merge_and_unload()
        merged_dir = "/tmp/sft-merged"
        merged.save_pretrained(merged_dir)
        tokenizer.save_pretrained(merged_dir)
        merged.push_to_hub(job["hub_model_id"], private=job["private"])
        # Model push uploads weights only; the tokenizer needs its own push or
        # the repo cannot serve standalone (issue #196).
        tokenizer.push_to_hub(job["hub_model_id"], private=job["private"])
        from huggingface_hub import upload_folder

        upload_folder(
            folder_path=adapter_dir,
            path_in_repo="adapter",
            repo_id=job["hub_model_id"],
        )
        deviations = scheduler_deviations(args)
        for deviation in deviations:
            print(f"warning: recipe deviation: {deviation}")
        return {
            "hub_model_url": f"https://huggingface.co/{job['hub_model_id']}",
            "tokens_seen_approx": tokens_seen,
            "train_loss": float(stats.training_loss),
            "train_rows": len(rows),
            "solutions_coverage": solutions_coverage,
            "adapter_dir": adapter_dir,
            "deviations": deviations,
        }


def print_preflight(
    benchmark: str,
    language: str,
    base: str,
    replicate: int,
    hub_model_id: str,
    gpu: str,
    timeout: int,
    tier: int,
    solutions_repo: str | None = None,
) -> None:
    """Print the AGENTS.md pre-flight checklist before submitting the Modal job."""
    print("Pre-flight: sft finetune")
    print(f"  cell: benchmark={benchmark} language={language} base={base} replicate={replicate}")
    mode = f"question->solution ({solutions_repo})" if solutions_repo else "question->target"
    print(f"  completion: {mode}")
    print(f"  tier/floor: tier {tier}, planner name verified, floor cleared")
    print(f"  compute: Modal GPU {gpu}, timeout {timeout}")
    print(f"  persistence: {hub_model_id} (merged model; adapter kept alongside)")
    print("  tracking: wandb finetune run with resolved config, tokens, loss curve, Hub URL")


def main() -> None:

    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env", override=False)
    """Hydra entry point (deferred imports keep modal/hydra out of test collection)."""
    from hydra import main as hydra_main
    from omegaconf import DictConfig, OmegaConf

    @hydra_main(version_base=None, config_path="../../configs", config_name="sft_finetune")
    def hydra_main_fn(cfg: DictConfig) -> None:
        if modal is None:
            raise RuntimeError("sft finetuning needs the modal package: uv sync --extra modal")
        series = cfg.series
        bench_name, lang_code = cfg.benchmark.name, cfg.language.code
        base_role = cfg.base
        from pipeline.preflight import check_finetune_cell

        # No smoke bypass here: even a capped sft run submits a paid Modal job.
        deviation = cfg.deviation_note is not None
        hub_model_id = (
            require_deviation_hub_id(cfg.hub_model_id) if deviation else cfg.hub_model_id
        )
        if deviation:
            print(f"DEVIATION (off-matrix diagnostic): {cfg.deviation_note}")
        job = check_finetune_cell(
            series,
            benchmark=bench_name,
            base=base_role,
            language=lang_code,
            replicate=int(cfg.replicate),
            backend="sft",
            hub_model_id=hub_model_id,
            max_tier=int(cfg.max_tier),
            allow_name_mismatch=deviation,
        )
        sft = series["sft"]
        hyperparams = resolve_sft_hyperparams(series)
        seed = select_seed(list(sft["seeds"]), cfg.replicate)
        if cfg.learning_rate is not None and cfg.deviation_note is None:
            raise ValueError("learning_rate override needs deviation_note (deviation-only)")
        trainer_args = map_trainer_args(
            hyperparams, seed, cfg.max_rows, cfg.epochs, cfg.batch_size,
            cfg.learning_rate,
        )
        gpu = sft["gpu"]  # pinned; the Modal decorator cannot take a runtime override
        timeout = sft["timeout"]
        from pipeline.modal_runner.budget import (
            check_budget,
            estimate_usd,
            load_rates,
            record_spend,
        )

        rates = load_rates()
        check_budget(rates, estimate_usd(rates, gpu, timeout))
        solutions_repo = resolve_solutions_repo(
            cfg.solutions_dataset, job["train_dataset"],
            bool(series["sft"].get("solutions", False)),
            str(series["sft"].get("solutions_suffix", "-solutions")),
        )
        pin = float(series["sft"].get("min_coverage", 1.0))
        floor = validate_coverage_floor(
            float(cfg.min_coverage) if cfg.min_coverage is not None else pin,
            deviation,
            pin,
        )
        if solutions_repo is not None:
            from datasets import load_dataset as _load_hf_dataset

            train_ids = [
                str(row["id"])
                for row in _load_hf_dataset(job["train_dataset"], split="train")
            ]
            sol_ids = [
                str(row["id"])
                for row in _load_hf_dataset(solutions_repo, split="train")
            ]
            gaps = solutions_coverage_gaps(train_ids, sol_ids)
            coverage = check_solutions_coverage(train_ids, set(sol_ids), floor)
            print(
                f"solutions coverage {coverage:.3f} "
                f"({len(train_ids) - len(gaps)}/{len(train_ids)} rows joined; "
                f"floor {floor})"
            )
        print_preflight(
            bench_name, lang_code, base_role, cfg.replicate, hub_model_id, gpu, timeout, job["tier"],
            solutions_repo,
        )
        modal_job = {
            "trainer_args": trainer_args,
            "base_model": series["base_models"][base_role],
            "train_repo": job["train_dataset"],
            "train_language": lang_code,
            "solutions_repo": solutions_repo,
            "min_coverage": floor,
            "min_coverage_pin": pin,
            "deviation": deviation,
            "hub_model_id": hub_model_id,
            "private": bool(cfg.private),
            "wandb_run": run_name_for(bench_name, lang_code, base_role, cfg.replicate) + ("-dev" if deviation else ""),
            "resolved_config": OmegaConf.to_container(cfg, resolve=True),
        }
        job_label = f"sft-{bench_name}-{lang_code}-{base_role}-r{cfg.replicate}"
        # The CLI runs as a bare process, so the app runs ephemerally here: spawn
        # and harvest both need the hydration it provides (issue #188).
        with app.run():
            if cfg.resume_call_id:
                call_id = str(cfg.resume_call_id)
                print(f"resuming Modal call {call_id} (harvest-only; no spawn)")
                call = modal.FunctionCall.from_id(call_id)
            else:
                call = train_lora.spawn(modal_job)
                call_id = call.object_id
                print(f"Modal function call id: {call_id}")
                handle_path = write_call_handle(
                    cfg.output_dir,
                    job_label,
                    {
                        "call_id": call_id,
                        "gpu": gpu,
                        "timeout": timeout,
                        "hub_model_id": hub_model_id,
                        "train_repo": job["train_dataset"],
                    },
                )
                print(f"call handle written to {handle_path}")
            base_model = series["base_models"][base_role]
            result = get_with_spend(
                call, lambda seconds: record_spend(rates, gpu, seconds, job_label, base_model)
            )
        print(
            f"Pushed to {result['hub_model_url']}; loss {result['train_loss']} "
            f"on {result.get('train_rows', '?')} rows "
            f"(solutions coverage {result.get('solutions_coverage', '?')})"
        )

    hydra_main_fn()


if __name__ == "__main__":
    main()
