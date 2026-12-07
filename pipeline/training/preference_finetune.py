"""Offline preference tuning on Modal (approach C; issue #182).

Trains LoRA adapters with TRL preference trainers on -rft-pairs sidecars
(chosen = target-matching trace, rejected = genuine wrong trace), from
the same base, LoRA shape, seeds and GPU as the sft backend so the
RFT-SFT vs preference comparison is apples-to-apples except the loss.

Methods (TRL 1.19 reality: ORPOTrainer/SimPOTrainer were dropped in TRL
1.x, so they are not arms here):
- kto: unpaired good/bad labels (KTO auto-unpairs the pairs rows);
  strong reasoning datum over DPO (Ethayarajh et al., ICML 2024).
- dpo_discopop: DPO with discopop + sft losses (the DPOP-family fix
  plus SFT loss on chosen; never vanilla DPO on math, Pal et al.).
- dpo_sigmoid: vanilla DPO, the predicted-negative control.

GRPO-lite (online, verifier reward) needs a vLLM rollout image and is a
follow-up module, not this one. Heavy imports (torch, transformers,
peft, trl) live inside the Modal function so tests run without them;
helpers the remote function uses are defined in this file (Modal ships
the app file, not the pipeline package).
"""

import sys
from collections.abc import Collection
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    import modal
except ImportError:
    modal = None  # type: ignore[assignment]

METHODS = ("kto", "dpo_discopop", "dpo_sigmoid")

REQUIRED_METHOD_HYPERPARAMS = (
    "learning_rate",
    "n_epochs",
    "beta",
    "per_device_batch_size",
    "gradient_accumulation_steps",
    "max_length",
)

# Loss names TRL 1.19 implements (verified against the pinned source, not
# the docs): unknown names fail fast locally instead of on a paid GPU.
KTO_LOSS_TYPES = ("kto", "apo_zero_unpaired")
DPO_LOSS_TYPES = (
    "sigmoid", "hinge", "ipo", "exo_pair", "nca_pair", "robust",
    "bco_pair", "sppo_hard", "aot", "aot_unpaired", "apo_zero",
    "apo_down", "discopop", "sft", "sigmoid_norm", "udpo",
)

REQUIRED_PAIR_COLUMNS = ("id", "language", "chosen", "rejected")


def require_method_hyperparams(methods: Any, method: str) -> dict[str, Any]:
    """Pinned hyperparams for one preference method; refuse when null/partial."""
    if method not in METHODS:
        raise ValueError(f"unknown preference method {method!r}; expected one of {METHODS}")
    if methods is None:
        raise ValueError("preference methods are null; pin configs/preference_finetune.yaml methods first")
    fields = dict(methods.get(method) or {})
    missing = [key for key in REQUIRED_METHOD_HYPERPARAMS if fields.get(key) is None]
    if method == "kto":
        if fields.get("loss_type") is None:
            missing.append("loss_type")
        elif fields["loss_type"] not in KTO_LOSS_TYPES:
            raise ValueError(
                f"unknown kto loss_type {fields['loss_type']!r}; "
                f"expected one of {KTO_LOSS_TYPES}"
            )
    else:
        if not isinstance(fields.get("loss_types"), (list, tuple)) or not fields["loss_types"]:
            missing.append("loss_types")
        weights = fields.get("loss_weights")
        losses = list(fields.get("loss_types") or [])
        unknown = [loss for loss in losses if loss not in DPO_LOSS_TYPES]
        if unknown:
            raise ValueError(f"unknown dpo loss_types {unknown}; expected subset of {DPO_LOSS_TYPES}")
        if weights is not None and len(list(weights)) != len(losses):
            raise ValueError(
                f"loss_weights length {len(list(weights))} must match "
                f"loss_types length {len(losses)}"
            )
        if fields.get("truncation_mode") is None:
            missing.append("truncation_mode")
        if "discopop" in losses and fields.get("discopop_tau") is None:
            missing.append("discopop_tau")
    if missing:
        raise ValueError(f"method {method!r} lacks required fields: {missing}")
    return fields


def format_pref_prompt(instruction: str, question: str) -> str:
    """Preference prompt: same rendering as the SFT path minus the completion."""
    return f"{instruction}\n\n{question}"


def validate_pairs_schema(columns: Collection[str]) -> None:
    """Refuse a pairs sidecar missing the trainer's join columns."""
    missing = [col for col in REQUIRED_PAIR_COLUMNS if col not in columns]
    if missing:
        raise ValueError(f"pairs sidecar lacks required columns: {missing}")


def validate_coverage_floor(
    min_coverage: float, deviation: bool, pin: float = 1.0
) -> float:
    """Coverage floor both gates enforce (CLI pre-submit and remote).

    Same rule as the sft backend: the floor may not go below the series
    pin without a deviation note (matrix cells train at the pin).
    (Local copy: the remote function cannot import pipeline modules.)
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


def check_pairs_coverage(
    train_ids: list[str], available: Collection[str], min_coverage: float = 1.0
) -> float:
    """Refuse a pairs sidecar below the coverage floor; return the coverage.

    Same semantics as the sft backend's sidecar check. RFT pairs are
    partial by construction (rows need both a correct and a wrong
    trace), so pilots pass an explicit floor and train on the covered
    subset. (Local copy: the remote function cannot import pipeline.)
    """
    missing = [row_id for row_id in train_ids if row_id not in available]
    coverage = (len(train_ids) - len(missing)) / len(train_ids) if train_ids else 0.0
    if coverage < min_coverage:
        raise ValueError(
            f"pairs sidecar covers {coverage:.3f} of train ids ({len(missing)} missing, "
            f"e.g. {missing[:5]}), below min_coverage {min_coverage}"
        )
    return coverage


def check_pairs_language(train_language: str, pair_languages: list[str]) -> None:
    """Refuse a pairs sidecar whose rows are not all in the train language.

    GSM8K ids are identical across languages, so id coverage cannot catch
    joining min rows with a jv pairs sidecar; the language column can.
    """
    wrong = sorted({language for language in pair_languages if language != train_language})
    if wrong:
        raise ValueError(
            f"pairs sidecar mixes languages {wrong}, expected {train_language!r}"
        )


def parse_target_modules(spec: str) -> str | list[str]:
    """PEFT target modules from the pinned spec (all-linear or comma list)."""
    return spec if spec == "all-linear" else [part.strip() for part in spec.split(",")]


def warmup_steps_for(warmup_ratio: float, n_rows: int, batch_size: int, epochs: float) -> int:
    """Warmup steps from the pinned ratio (transformers 5.x keeps steps only).

    Single-device: optimizer steps are ceil(rows / batch) per epoch over
    the EFFECTIVE batch (per-device times accumulation), which the
    caller passes as batch_size.
    """
    import math

    total = math.ceil(n_rows / batch_size) * epochs
    return max(0, int(warmup_ratio * total))


def run_name_for(benchmark: str, language: str, base: str, replicate: int, method: str) -> str:
    """wandb run name from the train identity plus the pref backend marker."""
    return f"finetune-{benchmark}-{language}-{base}-r{replicate}-pref-{method}"


def effective_rows(method: str, n_pairs: int) -> int:
    """Rows the trainer iterates per epoch: KTO unpairs to 2N, DPO stays N."""
    return 2 * n_pairs if method == "kto" else n_pairs


def build_trainer_kwargs(
    method: str, args: dict[str, Any], warmup_steps: int, wandb_run: str
) -> dict[str, Any]:
    """Config kwargs for KTOConfig/DPOConfig (field names match TRL 1.19).

    KTOConfig has no truncation_mode (KTO truncates to max_length keeping
    the start); max_length headroom covers our traces, so the asymmetry
    never triggers. DPO carries the loss combo plus truncation_mode.
    """
    kwargs: dict[str, Any] = {
        "output_dir": "/tmp/pref",
        "learning_rate": args["learning_rate"],
        "num_train_epochs": args["num_train_epochs"],
        "per_device_train_batch_size": args["per_device_train_batch_size"],
        "gradient_accumulation_steps": args["gradient_accumulation_steps"],
        "lr_scheduler_type": args["lr_scheduler_type"],
        "warmup_steps": warmup_steps,
        "weight_decay": args["weight_decay"],
        "max_grad_norm": args["max_grad_norm"],
        "seed": args["seed"],
        "report_to": ["wandb"],
        "run_name": wandb_run,
        "logging_steps": 10,
        "save_strategy": "no",
        "max_length": args["max_length"],
        "beta": args["beta"],
    }
    if method == "kto":
        kwargs["loss_type"] = args["loss_type"]
        return kwargs
    kwargs["loss_type"] = list(args["loss_types"])
    kwargs["truncation_mode"] = args["truncation_mode"]
    if args.get("loss_weights") is not None:
        kwargs["loss_weights"] = list(args["loss_weights"])
    if args.get("discopop_tau") is not None:
        kwargs["discopop_tau"] = args["discopop_tau"]
    return kwargs


if modal is not None:
    app = modal.App(name="qc-native-preference")
    pref_image = modal.Image.debian_slim(python_version="3.12").uv_pip_install(
        "torch==2.9.1",
        # 5.16.1 is verified qwen3_5-capable (issue #190); 4.56.2 cannot load
        # the checkpoint and it ships no remote code.
        "transformers==5.16.1",
        "accelerate",
        "peft>=0.11.0",
        # Same pin as the sft backend (issue #194); DPO/KTO APIs verified
        # against this exact version before writing the trainer calls.
        "trl==1.19.0",
        "datasets>=2.16.0",
        "pyarrow>=14.0.0",
        "huggingface_hub",
        "wandb",
        "pyyaml",
    )

    @app.function(
        image=pref_image,
        gpu="A100",
        timeout=7200,
        secrets=[modal.Secret.from_name("huggingface"), modal.Secret.from_name("wandb")],
    )
    def train_preference(job: dict[str, Any]) -> dict[str, Any]:
        """Train one LoRA adapter with a preference loss; returns run metadata."""
        import torch
        from datasets import Dataset, load_dataset
        from peft import LoraConfig
        from transformers import AutoModelForCausalLM, AutoTokenizer

        args = job["trainer_args"]
        method = job["method"]
        if method not in METHODS:
            raise ValueError(f"unknown preference method {method!r}; expected one of {METHODS}")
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
        pair_rows = load_dataset(job["pairs_repo"], split="train")
        validate_pairs_schema(pair_rows.column_names)
        pairs = {str(row["id"]): row for row in pair_rows}
        pairs_coverage = check_pairs_coverage(
            [str(row["id"]) for row in rows], pairs,
            validate_coverage_floor(
                float(job.get("min_coverage", 1.0)),
                bool(job.get("deviation", False)),
                float(job.get("min_coverage_pin", 1.0)),
            ),
        )
        check_pairs_language(
            job["train_language"], [str(row["language"]) for row in pair_rows]
        )
        if pairs_coverage < 1.0:
            n_before = len(rows)
            rows = rows.filter(lambda row: str(row["id"]) in pairs)
            print(
                f"partial pairs: training on {len(rows)}/{n_before} "
                f"covered rows (coverage {pairs_coverage:.3f})"
            )
        prompts = [
            format_pref_prompt(str(row["instruction"]), str(row["question"]))
            for row in rows
        ]
        train_dataset = Dataset.from_dict({
            "prompt": prompts,
            "chosen": [str(pairs[str(row["id"])]["chosen"]) for row in rows],
            "rejected": [str(pairs[str(row["id"])]["rejected"]) for row in rows],
        })
        print(f"training {method} on {len(train_dataset)} preference pairs")
        peft_config = LoraConfig(
            r=args["lora_r"],
            lora_alpha=args["lora_alpha"],
            lora_dropout=args["lora_dropout"],
            target_modules=parse_target_modules(args["lora_trainable_modules"]),
            task_type="CAUSAL_LM",
        )
        eff_batch = args["per_device_train_batch_size"] * args["gradient_accumulation_steps"]
        # KTO unpairs to 2N rows per epoch (DPO iterates N pairs), so the
        # warmup denominator is the trainer's effective rows; same-epoch
        # KTO/DPO step counts still differ by ~2x (comparison caveat).
        n_effective = effective_rows(method, len(train_dataset))
        warmup_steps = warmup_steps_for(
            args["warmup_ratio"], n_effective, eff_batch, args["num_train_epochs"]
        )
        trainer_kwargs = build_trainer_kwargs(method, args, warmup_steps, job["wandb_run"])
        if method == "kto":
            from trl import KTOConfig, KTOTrainer

            trainer = KTOTrainer(
                model=model,
                ref_model=None,
                args=KTOConfig(**trainer_kwargs),
                train_dataset=train_dataset,
                processing_class=tokenizer,
                peft_config=peft_config,
            )
        else:
            from trl import DPOConfig, DPOTrainer

            trainer = DPOTrainer(
                model=model,
                ref_model=None,
                args=DPOConfig(**trainer_kwargs),
                train_dataset=train_dataset,
                processing_class=tokenizer,
                peft_config=peft_config,
            )
        stats = trainer.train()
        adapter_dir = "/tmp/pref-adapter"
        trainer.model.save_pretrained(adapter_dir)
        merged = trainer.model.merge_and_unload()
        merged_dir = "/tmp/pref-merged"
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
        return {
            "hub_model_url": f"https://huggingface.co/{job['hub_model_id']}",
            "method": method,
            "train_loss": float(stats.training_loss),
            "train_rows": len(train_dataset),
            "train_rows_effective": n_effective,
            "pairs_coverage": pairs_coverage,
            "adapter_dir": adapter_dir,
        }


def map_trainer_args(
    lora: dict[str, Any],
    method_params: dict[str, Any],
    seed: int,
    max_rows: int | None = None,
    epochs: int | None = None,
    learning_rate_override: float | None = None,
) -> dict[str, Any]:
    """Trainer arguments: series LoRA shape plus the method's pinned recipe.

    LoRA, seeds, scheduler, warmup, grad norm and weight decay are the
    series sft constants (comparability with the sft backend); the loss,
    beta, learning rate, epochs, batch and length cap are the method's
    pinned recipe. learning_rate_override is deviation-only.
    """
    lr = learning_rate_override if learning_rate_override is not None else method_params["learning_rate"]
    return {
        "learning_rate": float(lr),
        "num_train_epochs": float(epochs if epochs is not None else method_params["n_epochs"]),
        "per_device_train_batch_size": int(method_params["per_device_batch_size"]),
        "gradient_accumulation_steps": int(method_params["gradient_accumulation_steps"]),
        "max_length": int(method_params["max_length"]),
        "truncation_mode": (
            str(method_params["truncation_mode"])
            if method_params.get("truncation_mode") is not None else None
        ),
        "beta": float(method_params["beta"]),
        "loss_type": method_params.get("loss_type"),
        "loss_types": list(method_params["loss_types"]) if method_params.get("loss_types") else None,
        "loss_weights": list(method_params["loss_weights"]) if method_params.get("loss_weights") else None,
        "discopop_tau": (
            float(method_params["discopop_tau"])
            if method_params.get("discopop_tau") is not None else None
        ),
        "lora_r": int(lora["lora_r"]),
        "lora_alpha": int(lora["lora_alpha"]),
        "lora_dropout": float(lora["lora_dropout"]),
        "lora_trainable_modules": str(lora["lora_trainable_modules"]),
        "lr_scheduler_type": str(lora["lr_scheduler_type"]),
        "warmup_ratio": float(lora["warmup_ratio"]),
        "max_grad_norm": float(lora["max_grad_norm"]),
        "weight_decay": float(lora["weight_decay"]),
        "seed": seed,
        "max_rows": max_rows,
    }


def select_pref_backend(
    series: Any,
    benchmark: str,
    base_role: str,
    train_language: str,
    replicate: int,
    method: str,
    deviation: bool,
) -> str:
    """Backend cell a preference run trains against.

    Matrix runs use the method's own cell (exact planner-name check
    downstream); deviation pilots on a series without pref cells ride
    the sft cell for the same train tuple (dev-* Hub id enforced
    downstream). Non-deviation runs without a method cell keep the
    method so the check below raises the no-cell error.
    """
    from pipeline.preflight import find_finetune

    if (
        find_finetune(series, benchmark, base_role, train_language, method, replicate)
        is not None
    ):
        return method
    if deviation:
        return "sft"
    return method


def resolve_pairs_repo(explicit: str | None, train_dataset: str) -> str:
    """Pairs repo for preference training (explicit flag wins).

    Defaults to {train_dataset} plus the -rft-pairs suffix, the
    conventional output of the sampler's pairs mode. A blank explicit
    value is refused (it would silently fall back to the default).
    """
    if explicit is not None:
        if not explicit.strip():
            raise ValueError("pairs_dataset is blank; pass a repo id or null for the default")
        return explicit
    return f"{train_dataset}-rft-pairs"


def print_preflight(
    method: str,
    benchmark: str,
    language: str,
    base: str,
    replicate: int,
    hub_model_id: str,
    gpu: str,
    timeout: int,
    tier: int,
    pairs_repo: str,
) -> None:
    """Print the AGENTS.md pre-flight checklist before submitting the Modal job."""
    print("Pre-flight: preference finetune")
    print(f"  cell: benchmark={benchmark} language={language} base={base} replicate={replicate}")
    print(f"  completion: {method} preference pairs ({pairs_repo})")
    print(f"  tier/floor: tier {tier}, planner cell verified, floor cleared")
    print(f"  compute: Modal GPU {gpu}, timeout {timeout}")
    print(f"  persistence: {hub_model_id} (merged model; adapter kept alongside)")
    print("  tracking: wandb finetune run with resolved config, tokens, loss curve, Hub URL")


def main() -> None:
    """Hydra entry point (deferred imports keep modal/hydra out of test collection)."""
    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env", override=False)
    from hydra import main as hydra_main
    from omegaconf import DictConfig, OmegaConf

    @hydra_main(version_base=None, config_path="../../configs", config_name="preference_finetune")
    def hydra_main_fn(cfg: DictConfig) -> None:
        if modal is None:
            raise RuntimeError("preference finetuning needs the modal package: uv sync --extra modal")
        from pipeline.preflight import check_finetune_cell
        from pipeline.training.sft_finetune import (
            get_with_spend,
            require_deviation_hub_id,
            require_pinned_hyperparams,
            select_seed,
            write_call_handle,
        )

        series = cfg.series
        bench_name, lang_code = cfg.benchmark.name, cfg.language.code
        base_role = cfg.base
        method = str(cfg.method)
        pref_block = series.get("pref")
        if pref_block is None or pref_block.get("methods") is None:
            raise ValueError(
                f"series {series.series} pins no pref.methods recipes; run "
                "preference training on a series that does (s01b+)"
            )
        # Plain-container the recipes: the helper takes dicts/lists, and
        # OmegaConf ListConfig is neither a list nor a tuple.
        method_params = require_method_hyperparams(
            OmegaConf.to_container(pref_block["methods"], resolve=True), method
        )
        # No smoke bypass here: even a capped run submits a paid Modal job.
        deviation = cfg.deviation_note is not None
        hub_model_id = (
            require_deviation_hub_id(cfg.hub_model_id) if deviation else cfg.hub_model_id
        )
        if deviation:
            print(f"DEVIATION (off-matrix diagnostic): {cfg.deviation_note}")
        backend = select_pref_backend(
            series, bench_name, base_role, lang_code,
            int(cfg.replicate), method, deviation,
        )
        job = check_finetune_cell(
            series,
            benchmark=bench_name,
            base=base_role,
            language=lang_code,
            replicate=int(cfg.replicate),
            backend=backend,
            hub_model_id=hub_model_id,
            max_tier=int(cfg.max_tier),
            allow_name_mismatch=deviation,
        )
        sft = series["sft"]
        lora = require_pinned_hyperparams(sft["hyperparams"])
        seed = select_seed(list(sft["seeds"]), cfg.replicate)
        if cfg.learning_rate is not None and cfg.deviation_note is None:
            raise ValueError("learning_rate override needs deviation_note (deviation-only)")
        trainer_args = map_trainer_args(
            lora, method_params, seed, cfg.max_rows, cfg.epochs,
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
        pairs_repo = resolve_pairs_repo(cfg.pairs_dataset, job["train_dataset"])
        from datasets import load_dataset as _load_hf_dataset

        train_ids = [
            str(row["id"])
            for row in _load_hf_dataset(job["train_dataset"], split="train")
        ]
        pair_rows = _load_hf_dataset(pairs_repo, split="train")
        validate_pairs_schema(pair_rows.column_names)
        pin = float(series["pref"].get("min_coverage", 1.0))
        floor = validate_coverage_floor(
            float(cfg.min_coverage) if cfg.min_coverage is not None else pin,
            deviation,
            pin,
        )
        pair_ids = [str(row["id"]) for row in pair_rows]
        coverage = check_pairs_coverage(train_ids, set(pair_ids), floor)
        n_joined = len(set(pair_ids) & set(train_ids))
        print(
            f"pairs coverage {coverage:.3f} "
            f"({n_joined}/{len(train_ids)} rows joined; floor {floor})"
        )
        print_preflight(
            method, bench_name, lang_code, base_role, cfg.replicate, hub_model_id,
            gpu, timeout, job["tier"], pairs_repo,
        )
        modal_job = {
            "trainer_args": trainer_args,
            "method": method,
            "base_model": series["base_models"][base_role],
            "train_repo": job["train_dataset"],
            "train_language": lang_code,
            "pairs_repo": pairs_repo,
            "min_coverage": floor,
            "min_coverage_pin": pin,
            "deviation": deviation,
            "hub_model_id": hub_model_id,
            "private": bool(cfg.private),
            "wandb_run": run_name_for(bench_name, lang_code, base_role, cfg.replicate, method) + ("-dev" if deviation else ""),
            "resolved_config": OmegaConf.to_container(cfg, resolve=True),
        }
        job_label = f"pref-{method}-{bench_name}-{lang_code}-{base_role}-r{cfg.replicate}"
        # The CLI runs as a bare process, so the app runs ephemerally here: spawn
        # and harvest both need the hydration it provides (issue #188).
        with app.run():
            if cfg.resume_call_id:
                call_id = str(cfg.resume_call_id)
                print(f"resuming Modal call {call_id} (harvest-only; no spawn)")
                call = modal.FunctionCall.from_id(call_id)
            else:
                call = train_preference.spawn(modal_job)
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
                        "pairs_repo": pairs_repo,
                        "method": method,
                    },
                )
                print(f"call handle written to {handle_path}")
            base_model = series["base_models"][base_role]
            result = get_with_spend(
                call, lambda seconds: record_spend(rates, gpu, seconds, job_label, base_model)
            )
        print(
            f"Pushed to {result['hub_model_url']}; {result.get('method', method)} loss "
            f"{result['train_loss']} on {result.get('train_rows', '?')} pairs "
            f"({result.get('train_rows_effective', '?')} effective rows; "
            f"pairs coverage {result.get('pairs_coverage', '?')})"
        )

    hydra_main_fn()


if __name__ == "__main__":
    main()
