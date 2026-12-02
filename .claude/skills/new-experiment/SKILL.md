---
name: new-experiment
description: Scaffold a new experiment (new domain/language/condition combination) in this repo. Use when starting an experiment, adding an experiment config, setting up a new run series, or when the user says "new experiment", "add a condition", or names a domain x language combo to study. Enforces config-driven experiments and controlled-experiment constants.
---

# New experiment

Pipelines are generic; experiments are configs. A new experiment is a new Hydra YAML plus CLI overrides, never a forked script.

## Protocol

1. **Define what is new**: a language, a benchmark, a condition, or a series. Read `docs/methodology.md` (the design and its tiers) and `docs/reproducibility.md` (registries and steps) first.
2. **Add the registry entry**:
   - language: copy `configs/language/_template.yaml` to `configs/language/{code}.yaml`; fill every field, decide the register and record why; add the code to `languages` in the series file.
   - benchmark: confirm the scorer is language-agnostic (`docs/benchmarks.md`); copy `configs/benchmark/_template.yaml` to `configs/benchmark/{name}.yaml`; add the name to `benchmarks` in the series file; extend `src/evals/tasks/translated_benchmark.py` only if the scorer type is new.
   - condition: add it under `conditions` in the series file with `train`, `tier`, `description`, any restriction keys (`eval_languages`, `exclude_eval_languages`, `benchmarks`, `bases`, `eval_variant`) and, for a training loop other than AutoScientist, `backend` with a matching `naming.backend_slugs` entry; activate it in `active_conditions`.
   - tier: to park a benchmark or a language above the minimum publishable unit (behind a gate, a floor rule or a decision), set it in the series `tiers` block (`tiers.benchmarks`, `tiers.languages`); a cell's tier is the maximum over its condition, benchmark and languages. Promoting is the same edit in reverse; never delete a condition to park it.
   - amendment: a constant the design defers to a phase (the second benchmark, the base size, the replicate count) is changed in the series file and logged in `docs/experiments.md` section 4 with the phase numbers that decided it, before the next paid run.
   - series: copy `configs/series/s01_language_medium.yaml` to a new file when any constant changes; never edit constants of a series that has runs.
3. **Derive the matrix**: `uv run pytest tests/test_registry.py` and `uv run python -m pipeline.plan [tier=0]`; the new cells, names and commands appear with their tiers. Paste the plan into `docs/experiments.md`. Tiers are bought in order, each after its go/no-go rule (`docs/methodology.md` section 11); tier 0 is gsm8k on en, id, jv, su and min with the native, English-anchor and Indonesian-pivot arms.
4. **Reuse the stage modules.** `src/evals/tasks/translated_benchmark.py` is the eval task for every benchmark; `pipeline/datagenerator/translate_benchmark.py` is the Adaption translation stage and `pipeline/datagenerator/gate.py` the gate (`mgsm_convert.py` is the legacy reference). Training stages are `pipeline/training/autoscientist_finetune.py` and `sft_finetune.py`, both gated by `pipeline/preflight.py`. If a stage can't express the experiment, add config keys (keep old configs working); don't hardcode.
5. **Names** come only from the series `naming` templates through `src/utils/registry.py` (see AGENTS.md).
6. **Phases**: for a new language run Phase 0 and Phase 1 of the methodology (covariates, calibration, probe, gate) before any full translation or finetune; record the results in `docs/experiments.md`.
7. **Pre-flight** (AGENTS.md checklist) before any paid run; smoke-test with `max_rows`/`--limit` small first.

## Controlled-experiment constants

All finetune conditions in a series must share: base models (ids from `client.autoscientist.list_models()`), `max_iterations`, `target_win_rate`, augmentation row counts, `data_format`, `training_type`, `train_on_inputs`, the pinned `hyperparams`, the `sft` block (seeds, GPU, timeout) for the transparent backend, the translation settings, the decoding settings and the `analysis` constants (primary family, equivalence bound, target detectable difference, floor and ceiling rules). These live in the series file under `autoscientist`, `sft`, `translation`, `generation` and `analysis`. Changing any constant starts a new series file; never edit a constant in place after runs exist. The exceptions are the deferred decisions above, which are amendments.

## Stage skills

Hand off to the stage skill for execution details: `datagen` (Adaption Adaptive Data + HF publish), `finetune` (AutoScientist + wandb + HF), `evaluate` (Inspect AI), `compute` (Modal).
