---
name: evaluate
description: Write and run Inspect AI evaluations for this project, including LLM-as-judge scoring, eval sweeps across domains/languages, viewing logs, and logging results to wandb. Use when creating eval tasks, running inspect eval, comparing models, setting up judges/win-rates, or analyzing eval results.
---

# Evaluation (Inspect AI)

Tasks live in `src/evals/tasks/`. The primary task is `translated_benchmark.py`: one parameterized `@task` for every benchmark in `configs/benchmark/` and every language in `configs/language/`, with the solver and scorer chosen from the benchmark registry (numeric match or option letter; both language-agnostic), the translated instruction read from the dataset, and the standard error clustered by `source_id`. `multilingual_qa.py` (model-graded) is kept for secondary judged metrics. `docs/benchmarks.md` lists which standard Inspect tasks can be translated and what each needs. Inspect docs serve markdown: `https://inspect.aisi.org.uk/<page>.html.md` (index `/llms.txt`).

## Task pattern (keep tasks parameterized)

```python
@task
def multilingual_qa(dataset_path=None, language="id", domain="general") -> Task:
    return Task(
        dataset=json_dataset(dataset_path, sample_fields={"input": "question", "target": "answer"}),
        # or: from inspect_ai.dataset import hf_dataset -> hf_dataset(f"sanggusti/{benchmark}-{language}", ...)
        solver=[generate()],
        scorer=model_graded_qa(),
        metadata={"domain": domain, "language": language},
    )
```

Task params are the experiment surface. Never fork a task per experiment; add parameters with defaults.

## Running

```bash
# Smoke with no model and no Hub access (mockllm scores 0 by design)
uv run inspect eval src/evals/tasks/translated_benchmark.py \
  --model mockllm/model -T benchmark=gsm8k -T language=id \
  -T dataset_path=../../../tests/fixtures/gsm8k_id_sample.jsonl --limit 2

# Single cell against a real checkpoint (smoke with --limit 20 first)
uv run inspect eval src/evals/tasks/translated_benchmark.py \
  --model hf/sanggusti/gsm8k-jv-s01_language_medium-gemma3-4b-r1 \
  -T benchmark=gsm8k -T language=jv --limit 20

# Secondary judged metric only (needs OPENAI_API_KEY or ANTHROPIC_API_KEY)
uv run inspect eval src/evals/tasks/multilingual_qa.py \
  --model openai/gpt-4o-mini -T language=jv -T domain=medicine --limit 5
```

- `--run-config` bundles task + model + generation settings in one file. `--model-role grader=...` / task `model_roles` pin the judge model separately from the model under eval.
- Logs land in `logs/` (`output_dir` of `configs/eval_sweep.yaml`, used by `pipeline/evals/run_cells.py`; set `INSPECT_LOG_DIR` or `--log-dir`). Inspect with `uv run inspect view`.
- Finetuned checkpoints: serve them on Modal (see the `compute` skill) and eval via the OpenAI-compatible endpoint (`--model openai-api/...`), or eval HF models directly via `--model hf/sanggusti/...` (needs `[training]` extra + GPU).

## Judging (secondary metrics only; the primary metric is accuracy under a language-agnostic scorer)

- No LLM judge in primary metrics (methodology section 8). Judged metrics are secondary, with a fixed judge bound through `--model-role grader=...` and fetched with `required=True`.
- Built-ins: `model_graded_qa()` / `model_graded_fact()`; customize `template`, `instructions`, `grader_model`, multi-judge voting by passing a list of models.
- Project judge prompts: `src/prompts/judge.py` (rubric + pairwise essay judges), `src/prompts/medical_tasks.py` (medical extraction + privacy judges).
- **English-bias pitfall** (docs/research/4_datasets_evaluation.md): LLM judges favor English/high-resource outputs. Grade with explicit rubrics, instruct the judge in the target language where feasible, and keep the English regression check (every finetuned model scored on the English test split).
- The matrix comes from `uv run python -m pipeline.plan format=commands stage=eval [tier=0]`; one log directory and one wandb run per cell; run every cell with `--limit 20` first. Two protocol constraints from the installed scorers: keep the literal `ANSWER:` marker in every translated instruction, and keep English number formatting (`1.500` scores as 1.5).

## Results -> wandb

Read scores from the eval log and log via `src/utils/tracking.py` (wandb run + samples Table + Weave call, see `docs/tracking.md`): project `qc_native_preference_tuning`, run `eval-{benchmark}-{language}-{condition}-{base}-r{replicate}`, tags include benchmark, language, condition, base role; log accuracy plus the log file path and HF model/dataset URLs.
