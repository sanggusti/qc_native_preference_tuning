# AGENTS.md

## Project overview

Research codebase on the **language of finetuning data** for Indonesian and its regional languages: holding base model, task content and pipeline fixed, when a model is evaluated in a target language (Indonesian `id`, Javanese `jv`, Sundanese `su`, Minangkabau `min`, Acehnese `ace`, English `en` as reference, more to be added), is it better finetuned on data translated into that language, kept in English, translated into Indonesian as a pivot, or pooled across the languages? The cross-language ordering of accuracy is reported alongside with its covariates (exposure, translation quality, tokenizer fertility); a claim that one language is a "smarter" medium is not estimable with this design and is not made. Experiments cross benchmarks (gsm8k first; medpool decided 2026-11-27 as the second benchmark, other standard Inspect tasks later) x languages x finetuning conditions, with the same items translated per language. Execution series is S01c (S01 design record, S01m/S01a evidence, S01b k=3, S01c k=8); see the series lineage in `README.md` and `docs/experiments.md`. The proposal is `docs/research.md`, the pre-registered design is `docs/methodology.md`, the mechanics are `docs/reproducibility.md`, and the literature review is in `docs/research/`.

This is a research repo, not a product. The workflow is tool-driven:

**Adaption** (dataset enhancement + translation) -> **HuggingFace Hub** (publish datasets/models) -> **Inspect AI** (evals) -> **wandb** (experiment tracking), with compute on **Modal** (GPU: the `sft` LoRA backend that runs every finetune since the 2026-12-05 amendment, plus inference and NLLB). The managed AutoScientist loop stays in the S01 design record and returns for S02. (Lightning AI is down; never route work to Lightning/litai.)

## Setup and commands

- Package manager is `uv`. Always use the repo venv, never system Python: `uv run <cmd>` or `.venv/bin/python`.
- Python is pinned to 3.12 (`.python-version`, `requires-python <3.14`): Hydra 1.3 argparse crashes on 3.14 and the Modal image builder supports 3.10 to 3.13 only. `uv sync` picks the pinned version automatically.
- Install: `uv sync --extra training --extra modal --extra dev` (all extras; every stage needs them).
- Tests: `uv run pytest` (live-API tests skip automatically when keys are missing).
- Lint: `uv run ruff check .`
- Smoke an Inspect eval with no model and no Hub access: `uv run inspect eval src/evals/tasks/translated_benchmark.py --model mockllm/model -T benchmark=gsm8k -T language=id -T dataset_path=../../../tests/fixtures/gsm8k_id_sample.jsonl --limit 2` (`multilingual_qa.py` is kept only for secondary judged metrics).
- Run a pipeline (Hydra registry groups + CLI overrides): `uv run python -m pipeline.datagenerator.translate_benchmark benchmark=gsm8k language=jv split=test max_rows=20`

## Tool routing

Use the platform built for the job. Do not hand-roll what a platform already does.

| Need | Tool | Entry point |
| --- | --- | --- |
| Dataset enhancement, translation, preference pairs | Adaption Adaptive Data (`client.datasets`) | `pipeline/datagenerator/` |
| Finetuning (backend `sft`, the default: plain LoRA with fixed seeds on RFT traces) | Modal with peft and trl | `pipeline/training/sft_finetune.py` |
| Finetuning (managed SFT loop, S01 design record and S02 only) | Adaption AutoScientist (`client.autoscientist`) | `pipeline/training/autoscientist_finetune.py` |
| Preference tuning (KTO, DPO-sigmoid, DPO-discopop on RFT pairs) | Modal with trl | `pipeline/training/preference_finetune.py` |
| Evaluations | Inspect AI tasks | `src/evals/tasks/` |
| Experiment tracking, run metadata, lineage | wandb + Weave (`src/utils/tracking.py`) | wraps every stage |
| Publishing datasets and models | HF Hub (`push_to_hub`) | after datagen / finetune |
| GPU compute (inference, custom training, batch jobs) | Modal | `pipeline/modal_runner/` |

Reuse existing functions before writing new ones. Reference implementations: `pipeline/datagenerator/translate_benchmark.py` (registry-driven Adaption translate -> gate columns -> HF push; `pipeline/datagenerator/evals_translate/mgsm_convert.py` is the legacy preference-pair reference, not used in S01), `src/evals/tasks/translated_benchmark.py` (parameterized Inspect task for every benchmark and language), `pipeline/modal_runner/sample_modal_inference.py` (Modal app + secrets; pin `python_version="3.12"` on images).

## Experiment configuration

**Pipelines are generic; experiments are configs.** This is mandatory.

- Three registries define an experiment: `configs/language/{code}.yaml` (one file per language), `configs/benchmark/{name}.yaml` (one file per standard task; the scorer must be language-agnostic), and `configs/series/{series}.yaml` (base models, languages, benchmarks, a `tiers` block that parks a benchmark or a language above the minimum publishable unit, conditions with tiers and an optional training `backend`, replicates, pinned AutoScientist, `sft` and translation constants, `analysis` constants such as the equivalence bound and the floor rule, naming templates). Templates: `configs/language/_template.yaml`, `configs/benchmark/_template.yaml`; stage-level templates remain under `configs/datagenerator/` and `configs/evals/`; per-run stage schemas live at `configs/` root (`translate_benchmark.yaml`, `autoscientist_finetune.yaml`, `sft_finetune.yaml`, `derive_split.yaml`, `eval_sweep.yaml`, `calibrate_flores.yaml`, `review_kit.yaml`, `plan.yaml`). There is no `configs/training/` directory.
- `uv run python -m pipeline.plan [series=...] [tier=0] [format=commands stage=datagen|finetune|eval]` expands a series into every dataset, finetune and eval cell with its derived names and command. A cell's tier is the maximum of its condition, benchmark and language tiers; `tier=0` is the minimum publishable unit and tiers are bought in order, each after its go/no-go rule in `docs/methodology.md` section 11. Paste the plan into `docs/experiments.md` before the first paid run of a series.
- Never hardcode experiment parameters (language, benchmark, model, dataset repo, row counts, register, seeds, bounds) in pipeline code. New language or benchmark = one registry file plus its code in the series list (and a `tiers` entry if it must wait for a gate); new experiment = new series file plus CLI overrides, reusing the existing stage modules. Parking or promoting a benchmark, a language or a condition is a tier change in the series file, never a deletion.
- If a pipeline can't express a new experiment, extend it with new config keys, keeping old configs working.
- Register each series in `docs/experiments.md` (config path, plan counts, HF artifacts, wandb runs, spend ledger, amendments).

### Naming conventions

- HF datasets: `sanggusti/{benchmark}-{language}` with splits `train` and `test` (e.g. `sanggusti/gsm8k-jv`); derived eval splits add a suffix (`-rt`, `-nllb`, `-pro1`); the pooled training set is `sanggusti/{benchmark}-all`.
- HF models: `sanggusti/{benchmark}-{train_language}-{series}-{base}{backend_slug}-r{replicate}` (e.g. `sanggusti/gsm8k-jv-s01c_language_medium-qwen35-2b-sft-r1`; backend slugs: sft `-sft`, kto `-kto`, dpo_sigmoid `-dpo`, dpo_discopop `-discopop`).
- wandb: project `qc_native_preference_tuning`, run name `{stage}-{benchmark}-{language}-{condition}-{base}-r{replicate}` (stages: `datagen`, `finetune`, `eval`), tags for benchmark, language, condition, base role and series. Log the resolved Hydra config as the wandb run config.
- Names are produced only by `src/utils/registry.py:expand_matrix` from the series `naming` templates; no stage composes a name by hand.
- Controlled-experiment constants: same base models (pinned primary `Qwen/Qwen3.5-2B`, contrast `meta-llama/Llama-3.2-3B-Instruct` since the 2026-12-05 floor decision; any HF id allowed on the sft backend), same RFT data pins, the `sft` block (seeds, GPU, timeout; hyperparameters from the pinned literature recipe: lr 2e-4, r 16, alpha 32, cosine, 3 epochs), translation settings, decoding settings and the `analysis` block (primary family, equivalence bound, target detectable difference, floor and ceiling rules) across every condition of a series. (`max_iterations`, `target_win_rate`, `data_format` and the AutoScientist `hyperparams` pin belong to the S01 design record and S02, not to executed series.) Changing a constant means a new series file, not an edit to an existing one; a decision the design defers to a phase is recorded as an amendment in `docs/experiments.md`.

## Testing

Test necessary functions, not everything.

- Prefer using existing, already-tested functions over writing new code.
- New pipeline logic gets a small test following the existing style in `tests/`: no-network unit tests where possible (like `test_inspect.py`), live smoke tests that skip when the API key is absent (like `test_adaption.py`).
- Do not test third-party SDK behavior, impossible scenarios, or code that doesn't exist yet. TDD is not required; verify by running the real command when that's cheaper than a test.

## Pre-flight check (before any paid or long run)

Adaption runs, AutoScientist training, Modal GPU jobs, and eval sweeps cost money and time. Output this checklist before submitting; if an item can't be filled, stop and complete it first.

- Config: which YAML under `configs/` defines this run (path).
- Dataset verified: columns/schema confirmed (HF hub inspection or `datasets.get_status` row count).
- Model verified: base model id matches the series pin (any HF id on sft; S01-design runs check `client.autoscientist.list_models()`), and Inspect `--model` resolves.
- Persistence: `push_to_hub` target set; job storage is ephemeral.
- Tracking: wandb run will be created with the conventions above.
- Cost/timeout: value and justification (e.g. sft ~$0.45, preference ~$1.00, eval ~$0.20 per cell; Modal `timeout=` set).
- Smoke first: run with `max_rows`/`--limit` small before the full run.
- Tier and floor: the cell's tier is at or below the tier whose go/no-go rule has passed (`uv run python -m pipeline.plan tier=N` lists it), and for a finetune or a full-split translation the language cleared the Phase 2 floor rule (`analysis.floor`) on the pinned base, with the numbers in `docs/experiments.md`.

## Environment

Loaded from `.env` at repo root (via `python-dotenv`; `tests/conftest.py` loads it for tests, and every pipeline `main()` loads it with `override=False`). Status verified 2026-12-02:

- `ADAPTION_API_KEY` -> Adaption (dataset enhancement, translation). Set and working: `autoscientist.list_models()` and `datasets.list` succeed. Note the provisional S01 base ids (`google/gemma-3-4b-it`, `meta-llama/Llama-3.2-3B-Instruct`) are not on the live catalogue; the catalogue is copied into `docs/experiments.md` Phase 0. Executed series pin `Qwen/Qwen3.5-2B` / `meta-llama/Llama-3.2-3B-Instruct` (any HF id allowed on sft).
- `HF_TOKEN` -> HuggingFace Hub (datasets, models, repos). Set and working as user `sanggusti`; reads of `sanggusti/gsm8k-jv` succeed.
- `WANDB_API_KEY` -> wandb tracking. Set and working as entity `gustiwinata` (project `qc_native_preference_tuning`).
- `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` -> judge/baseline models for Inspect evals. Missing from `.env`; add before any judged eval or OpenAI/Anthropic baseline run.
- `MODAL_KEY` / `MODAL_SECRET` in `.env` are not read by any project code. Modal authenticates via `~/.modal.toml` (run `modal setup` once; this machine uses profile `sanggusti`). Verified working with `python_version="3.12"` images; local Python 3.14 cannot build Modal images.
- `LIGHTNING_API_KEY` / `LITAI_MODEL` are legacy keys; Lightning AI is down, never route work to Lightning/litai.
- `METR_KEY` is productivity-study tooling, unrelated to the research workflow.

Modal jobs read cloud secrets named `huggingface` and `wandb` (`modal.Secret.from_name(...)`), not the local `.env`. Both secrets exist in the `sanggusti` workspace (verified 2026-12-02).

## Literature first

Before building a new method or experiment: find the landmark paper, follow citations to recent improvements, read methodology sections, and extract concrete recipes ("dataset X + method Y + lr Z -> score W on benchmark V"). Validate datasets exist on HF Hub with the right schema. `docs/research/` already surveys this project's area; start there. Skip only for trivial non-code operations.

## Working style

- State assumptions; if multiple interpretations exist, present them instead of picking silently.
- Minimum code that solves the problem. No speculative abstractions or unrequested flexibility.
- Surgical changes: touch only what the task requires, match existing style, clean up only your own orphans.
- Define success criteria before multi-step work and verify each step.

## Communication

- Concise and direct. No restating the request. No em-dashes.
- Include direct URLs when referencing HF datasets/models, wandb runs, or Adaption runs.
- For errors: what went wrong, why, and the fix in progress.
- Run independent tool calls in parallel. Present options only on genuine ambiguity, otherwise act.
