"""Online GRPO with a verifier reward on Modal (GRPO-lite; issue #221).

Trains LoRA adapters with TRL GRPOTrainer on -rft-pairs prompts (chosen
rows are intermediate by construction: the base sampled both a correct
and a wrong trace), from the same base, LoRA shape, seeds and GPU as
the sft backend. Reward is the target-match verifier (1.0/0.0), the
eval's own correctness predicate.

Rollouts use in-trainer HF generate() (use_vllm=False), not vLLM.
Both vLLM modes are rejected with evidence: server mode syncs weights
trainer->server over NCCL (trl/generation/vllm_generation.py
sync_weights via update_named_params), which cannot cross Modal
containers, and a frozen-policy OpenAI server would be RFT, not GRPO;
colocate mode fails on Qwen3.5's split namespaces (smoke error): the
trainer-side PEFT names strip to clean model.* (proven by the pushed
adapter's base_model.model.model.layers.* keys) while the engine
builds Qwen3_5ForConditionalGeneration from architectures
(language_model.* / visual.*), so sync_weights dies on the first
segment and TRL 1.19 exposes no hf_overrides hook to redirect it.
(Checkpoints save and load under model.language_model.* via
transformers 5.x cross-layout mapping: the base, merged and
eval-server artifacts all use that layout, which is also why serving
works while syncing does not.) HF rollouts are slower; the pilot
stages dose instead (100 prompts, then the full pairs set).

Deviation-only: no series pins a grpo recipe, so every run needs a
deviation note and a sanggusti/dev-* id. Heavy imports live inside the
Modal function; helpers the remote function uses are defined in this
file (Modal ships the app file, not the pipeline package).
"""

import math
import re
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

REQUIRED_GRPO_COLUMNS = ("id", "language", "target")

# Vendored numeric end-match, mirroring the eval scorer exactly
# (translated_benchmark.numeric_match_locale -> inspect match_str with
# location="end", numeric=True): numeral normalization, numeric
# punctuation stripping, then the last whitespace-delimited word that
# parses as a number, compared at 5 significant digits. The unicode
# fallback (_parse_number tries unicode_number_to_float after float) is
# deliberately omitted: GSM8K traces are Latin-script, and the
# pairs-agreement test proves parity on real rows without it.
# Verbatim copies of the eval regexes (translated_benchmark.py), guards included.
_DECIMAL_COMMA = re.compile(r"(?<![\d.,])(\d+),(\d+)(?![\d,])")
_THOUSANDS_PERIOD = re.compile(r"(?<![\d.,])(\d{1,3}(?:\.\d{3})+)(?![\d.])")
_NUMERIC_TRIM = "!?;:()[]{}'\"`"
_LATEX_ESCAPE = re.compile(r"\\([$,£,€*_])")
_CURRENCY_STARS = re.compile(r"[$,£,€,*,_]")
_TRAILING_PERIOD = re.compile(r"\.(?=\s|$|\D)")


def normalize_numerals_local(text: str, target: str) -> str:
    """Rewrite Indonesian-style numerals into English formatting (eval parity)."""
    if not text:
        return text
    if "." in target:
        return _DECIMAL_COMMA.sub(r"\1.\2", text)
    return _THOUSANDS_PERIOD.sub(lambda m: m.group(1).replace(".", ""), text)


def _strip_numeric_punctuation(text: str) -> str:
    """Strip currency/stars and sentence-final periods (inspect parity)."""
    text = _LATEX_ESCAPE.sub(r"\1", text)
    text = _CURRENCY_STARS.sub("", text)
    return _TRAILING_PERIOD.sub("", text)


def _parse_number_word(word: str) -> float | None:
    """float() after punctuation trim, or None (inspect parity, no unicode)."""
    try:
        num = float(word.strip(_NUMERIC_TRIM))
    except ValueError:
        return None
    return num if math.isfinite(num) else None


def reward_match(completion: str, target: str) -> bool:
    """Verifier predicate: numeric end-match, else text endswith (eval parity).

    Vendored because the remote function cannot import the eval scorer.
    Parity with the eval predicate is proven by the pairs-agreement
    test over every committed pairs row, not by inspection.
    """
    import string

    def _strip_punctuation(text: str) -> str:
        return text.strip(string.whitespace + string.punctuation)

    normalized = normalize_numerals_local(completion or "", target or "")
    clean_target = (target or "").strip().casefold()
    target_num = _parse_number_word(_strip_numeric_punctuation(clean_target))
    if target_num is None:
        # Non-numeric target: inspect falls through to text endswith.
        return _strip_punctuation(normalized.strip().casefold()).endswith(
            _strip_punctuation(clean_target)
        )
    words = re.split(r"\s+", _strip_numeric_punctuation(normalized.strip().casefold()))
    for word in reversed(words):
        num = _parse_number_word(word)
        if num is not None:
            return format(num, ".5g") == format(target_num, ".5g")
    return False


def format_grpo_prompt(instruction: str, question: str) -> str:
    """Rollout prompt: same rendering as the SFT/RFT path minus the completion."""
    return f"{instruction}\n\n{question}"


def validate_grpo_schema(columns: Collection[str]) -> None:
    """Refuse a pairs sidecar missing the trainer's join columns."""
    missing = [col for col in REQUIRED_GRPO_COLUMNS if col not in columns]
    if missing:
        raise ValueError(f"pairs sidecar lacks required columns: {missing}")


def validate_coverage_floor(
    min_coverage: float, deviation: bool, pin: float = 1.0
) -> float:
    """Coverage floor both gates enforce (CLI pre-submit and remote).

    Same rule as the sft/pref backends: the floor may not go below the
    series pin without a deviation note.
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


def check_grpo_coverage(
    train_ids: list[str], available: Collection[str], min_coverage: float = 1.0
) -> float:
    """Share of train rows with a pairs sidecar row; refuse below the floor."""
    have = set(available)
    missing = [row_id for row_id in train_ids if row_id not in have]
    coverage = (len(train_ids) - len(missing)) / len(train_ids) if train_ids else 0.0
    if coverage < min_coverage:
        raise ValueError(
            f"pairs coverage {coverage:.3f} ({len(missing)} missing, "
            f"e.g. {missing[:5]}), below min_coverage {min_coverage}"
        )
    return coverage


def check_grpo_language(train_language: str, pair_languages: list[str]) -> None:
    """Refuse a pairs sidecar that is not fully in the train language."""
    bad = sorted({lang for lang in pair_languages if lang != train_language})
    if bad:
        raise ValueError(
            f"pairs sidecar mixes languages {bad} for train language {train_language!r}"
        )


def parse_target_modules(spec: str) -> str | list[str]:
    """PEFT target modules from the pinned spec (all-linear or comma list).

    (Local copy: the remote function cannot import pipeline modules.)
    """
    return spec if spec == "all-linear" else [part.strip() for part in spec.split(",")]


def warmup_steps_for(warmup_ratio: float, n_rows: int, batch_size: int, epochs: float) -> int:
    """Warmup steps from the pinned ratio (transformers 5.x keeps steps only).

    Single-device: optimizer steps are ceil(prompts / batch) per epoch;
    generations multiply rollouts, not optimizer steps.
    (Local copy: the remote function cannot import pipeline modules.)
    """
    import math

    total = math.ceil(n_rows / batch_size) * epochs
    return max(0, int(warmup_ratio * total))


def run_name_for(benchmark: str, language: str, base: str, replicate: int) -> str:
    """wandb run name from the train identity plus the grpo backend marker."""
    return f"finetune-{benchmark}-{language}-grpo-{base}-r{replicate}-dev"


def resolve_pairs_repo(explicit: str | None, train_dataset: str) -> str:
    """Pairs repo for GRPO prompts (explicit flag wins).

    Defaults to {train_dataset} plus the -rft-pairs suffix, the
    conventional output of the sampler's pairs mode. A blank explicit
    value is refused (it would silently fall back to the default).
    (Local copy: same rule as the pref backend.)
    """
    if explicit is not None:
        if not explicit.strip():
            raise ValueError("pairs_dataset is blank; pass a repo id or null for the default")
        return explicit
    return f"{train_dataset}-rft-pairs"


# HF rollout step time is ~166s (stage-1 measured); the 83-step stage-2
# dose needs ~3.8h + startup, past the series 7200s pin. Deviation
# module, so the longer bound lives here, not in any series file.
GRPO_TIMEOUT_SECONDS = 18000


if modal is not None:
    app = modal.App(name="qc-native-preference")
    grpo_image = modal.Image.debian_slim(python_version="3.12").uv_pip_install(
        "torch==2.9.1",
        # 5.16.1 is verified qwen3_5-capable (issue #190); 4.56.2 cannot load
        # the checkpoint and it ships no remote code.
        "transformers==5.16.1",
        "accelerate",
        "peft>=0.11.0",
        # Same pin as the sft/pref backends (issue #194); GRPOConfig kwargs
        # below use only long-stable names (no loss_type novelties).
        "trl==1.19.0",
        "datasets>=2.16.0",
        "pyarrow>=14.0.0",
        "huggingface_hub",
        "wandb",
    )

    @app.function(
        image=grpo_image,
        gpu="A100",
        timeout=GRPO_TIMEOUT_SECONDS,
        secrets=[modal.Secret.from_name("huggingface"), modal.Secret.from_name("wandb")],
    )
    def train_grpo(job: dict[str, Any]) -> dict[str, Any]:
        """Train one LoRA adapter with GRPO + verifier reward; returns run metadata."""
        import torch
        from datasets import Dataset, load_dataset
        from peft import LoraConfig
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from trl import GRPOConfig, GRPOTrainer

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
        pair_rows = load_dataset(job["pairs_repo"], split="train")
        validate_grpo_schema(pair_rows.column_names)
        pairs = {str(row["id"]): str(row["target"]) for row in pair_rows}
        pairs_coverage = check_grpo_coverage(
            [str(row["id"]) for row in rows], pairs,
            validate_coverage_floor(
                float(job.get("min_coverage", 1.0)),
                bool(job.get("deviation", False)),
                float(job.get("min_coverage_pin", 1.0)),
            ),
        )
        check_grpo_language(
            job["train_language"], [str(row["language"]) for row in pair_rows]
        )
        if pairs_coverage < 1.0:
            n_before = len(rows)
            rows = rows.filter(lambda row: str(row["id"]) in pairs)
            print(
                f"partial pairs: training on {len(rows)}/{n_before} "
                f"covered rows (coverage {pairs_coverage:.3f})"
            )
        train_dataset = Dataset.from_dict({
            "prompt": [
                format_grpo_prompt(str(row["instruction"]), str(row["question"]))
                for row in rows
            ],
            "target": [pairs[str(row["id"])] for row in rows],
        })
        print(f"training grpo on {len(train_dataset)} verifier-reward prompts")

        def verifier_reward(completions: list[str], target: list[str], **kwargs: Any) -> list[float]:
            del kwargs
            return [
                1.0 if reward_match(completion, gold) else 0.0
                for completion, gold in zip(completions, target, strict=True)
            ]

        peft_config = LoraConfig(
            r=args["lora_r"],
            lora_alpha=args["lora_alpha"],
            lora_dropout=args["lora_dropout"],
            target_modules=parse_target_modules(args["lora_trainable_modules"]),
            task_type="CAUSAL_LM",
        )
        grpo_config = GRPOConfig(
            output_dir="/tmp/grpo",
            learning_rate=args["learning_rate"],
            num_train_epochs=args["num_train_epochs"],
            per_device_train_batch_size=args["per_device_train_batch_size"],
            lr_scheduler_type=args["lr_scheduler_type"],
            warmup_steps=warmup_steps_for(
                args["warmup_ratio"],
                len(train_dataset),
                prompts_per_step(
                    args["per_device_train_batch_size"], args["num_generations"]
                ),
                args["num_train_epochs"],
            ),
            weight_decay=args["weight_decay"],
            max_grad_norm=args["max_grad_norm"],
            seed=args["seed"],
            report_to=["wandb"],
            run_name=job["wandb_run"],
            logging_steps=10,
            save_strategy="no",
            num_generations=args["num_generations"],
            temperature=args["temperature"],
            beta=args["beta"],
            max_completion_length=args["max_completion_length"],
            # use_vllm=False: Qwen3.5's hierarchy defeats TRL weight sync
            # (see module docstring); HF rollouts, staged dose instead.
            use_vllm=False,
        )
        trainer = GRPOTrainer(
            model=model,
            reward_funcs=verifier_reward,
            args=grpo_config,
            train_dataset=train_dataset,
            processing_class=tokenizer,
            peft_config=peft_config,
        )
        stats = trainer.train()
        adapter_dir = "/tmp/grpo-adapter"
        trainer.model.save_pretrained(adapter_dir)
        merged = trainer.model.merge_and_unload()
        merged_dir = "/tmp/grpo-merged"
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
            "train_loss": float(stats.training_loss),
            "train_rows": len(train_dataset),
            "pairs_coverage": pairs_coverage,
            "adapter_dir": adapter_dir,
        }


def prompts_per_step(generation_batch_size: int, num_generations: int) -> int:
    """Unique prompts per optimizer step; TRL requires batch % G == 0."""
    if generation_batch_size % num_generations != 0:
        raise ValueError(
            f"generation_batch_size ({generation_batch_size}) must be divisible "
            f"by num_generations ({num_generations})"
        )
    return generation_batch_size // num_generations


def map_trainer_args(
    lora: dict[str, Any],
    recipe: dict[str, Any],
    seed: int,
    max_rows: int | None = None,
) -> dict[str, Any]:
    """Trainer arguments: series LoRA shape plus the pilot GRPO recipe.

    LoRA, seeds, scheduler, warmup, grad norm and weight decay are the
    series sft constants (comparability with the sft/pref backends); the
    rollout count, temperature, beta, LR, epochs, batch and completion
    cap are the deviation pilot recipe. The batch counts generations
    (TRL divisibility checked here, free, before GPU).
    """
    prompts_per_step(
        int(recipe["per_device_batch_size"]), int(recipe["num_generations"])
    )
    return {
        "learning_rate": float(recipe["learning_rate"]),
        "num_train_epochs": float(recipe["n_epochs"]),
        "per_device_train_batch_size": int(recipe["per_device_batch_size"]),
        "num_generations": int(recipe["num_generations"]),
        "temperature": float(recipe["temperature"]),
        "beta": float(recipe["beta"]),
        "max_completion_length": int(recipe["max_completion_length"]),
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


def print_preflight(
    benchmark: str,
    language: str,
    base: str,
    replicate: int,
    hub_model_id: str,
    gpu: str,
    timeout: int,
    tier: int,
    pairs_repo: str,
    recipe: dict[str, Any],
) -> None:
    """Print the AGENTS.md pre-flight checklist before submitting the Modal job."""
    print("Pre-flight: grpo finetune (deviation-only)")
    print(f"  cell: benchmark={benchmark} language={language} base={base} replicate={replicate}")
    print(f"  completion: grpo verifier rollouts ({pairs_repo})")
    print(f"  tier/floor: tier {tier}, sft cell verified (preflight ride), floor cleared")
    print(f"  compute: Modal GPU {gpu}, timeout {timeout}")
    print(f"  persistence: {hub_model_id} (merged model; adapter kept alongside)")
    print("  tracking: wandb finetune run with resolved config, tokens, loss curve, Hub URL")
    print(
        f"  recipe: G={recipe['num_generations']} temp={recipe['temperature']} "
        f"beta={recipe['beta']} lr={recipe['learning_rate']} epochs={recipe['n_epochs']}"
    )


def main() -> None:
    """Hydra entry point (deferred imports keep modal/hydra out of test collection)."""
    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env", override=False)
    from hydra import main as hydra_main
    from omegaconf import DictConfig, OmegaConf

    @hydra_main(version_base=None, config_path="../../configs", config_name="grpo_finetune")
    def hydra_main_fn(cfg: DictConfig) -> None:
        if modal is None:
            raise RuntimeError("grpo finetuning needs the modal package: uv sync --extra modal")
        if cfg.deviation_note is None:
            raise ValueError(
                "grpo is deviation-only: no series pins a grpo recipe, so every run "
                "needs deviation_note and a sanggusti/dev-* hub_model_id"
            )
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
        hub_model_id = require_deviation_hub_id(cfg.hub_model_id)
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
            allow_name_mismatch=True,
        )
        sft = series["sft"]
        lora = require_pinned_hyperparams(sft["hyperparams"])
        seed = select_seed(list(sft["seeds"]), cfg.replicate)
        recipe = OmegaConf.to_container(cfg.grpo, resolve=True)
        trainer_args = map_trainer_args(lora, recipe, seed, cfg.max_rows)
        gpu = sft["gpu"]  # pinned; the Modal decorator cannot take a runtime override
        timeout = GRPO_TIMEOUT_SECONDS  # exceeds the series pin (see constant)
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
        validate_grpo_schema(pair_rows.column_names)
        pref_block = series.get("pref") or {}
        if cfg.min_coverage is not None:
            floor = validate_coverage_floor(float(cfg.min_coverage), True, 1.0)
        elif pref_block.get("min_coverage") is not None:
            # Same sidecar as the pref backend, so its pin is the floor.
            pin = float(pref_block["min_coverage"])
            floor = validate_coverage_floor(pin, True, pin)
        else:
            raise ValueError(
                "no coverage floor: pass min_coverage explicitly (the series "
                "pins no pref.min_coverage to borrow)"
            )
        pair_ids = [str(row["id"]) for row in pair_rows]
        coverage = check_grpo_coverage(train_ids, set(pair_ids), floor)
        n_joined = len(set(pair_ids) & set(train_ids))
        print(
            f"pairs coverage {coverage:.3f} "
            f"({n_joined}/{len(train_ids)} rows joined; floor {floor})"
        )
        print_preflight(
            bench_name, lang_code, base_role, cfg.replicate, hub_model_id,
            gpu, timeout, job["tier"], pairs_repo, recipe,
        )
        modal_job = {
            "trainer_args": trainer_args,
            "base_model": series["base_models"][base_role],
            "train_repo": job["train_dataset"],
            "train_language": lang_code,
            "pairs_repo": pairs_repo,
            "min_coverage": floor,
            "min_coverage_pin": floor,
            "deviation": True,
            "hub_model_id": hub_model_id,
            "private": bool(cfg.private),
            "wandb_run": run_name_for(bench_name, lang_code, base_role, cfg.replicate),
            "resolved_config": OmegaConf.to_container(cfg, resolve=True),
        }
        job_label = f"grpo-{bench_name}-{lang_code}-{base_role}-r{cfg.replicate}"
        # The CLI runs as a bare process, so the app runs ephemerally here: spawn
        # and harvest both need the hydration it provides (issue #188).
        with app.run():
            if cfg.resume_call_id:
                call_id = str(cfg.resume_call_id)
                print(f"resuming Modal call {call_id} (harvest-only; no spawn)")
                call = modal.FunctionCall.from_id(call_id)
            else:
                call = train_grpo.spawn(modal_job)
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
                    },
                )
                print(f"call handle written to {handle_path}")
            base_model = series["base_models"][base_role]
            result = get_with_spend(
                call, lambda seconds: record_spend(rates, gpu, seconds, job_label, base_model)
            )
        print(
            f"Pushed to {result['hub_model_url']}; grpo loss "
            f"{result['train_loss']} on {result.get('train_rows', '?')} prompts "
            f"(pairs coverage {result.get('pairs_coverage', '?')})"
        )

    hydra_main_fn()


if __name__ == "__main__":
    main()
