# Native Preference Tuning

[![CI](https://github.com/sanggusti/qc_native_preference_tuning/actions/workflows/actions.yml/badge.svg)](https://github.com/sanggusti/qc_native_preference_tuning/actions)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](.python-version)
[![HF Collection](https://img.shields.io/badge/HF-collection-yellow.svg)](https://huggingface.co/collections/sanggusti/indonesian-low-resource-native-preference-tuning-6b22a1ea54927132396b5094)

Which language should be the medium of finetuning for Indonesian and its regional languages?

## TL;DR

Tier-0 at k=8 (S01c pooled with S01b twins, 210/210 cells, Qwen3.5-2B, GSM8K):
English-anchored tuning is equivalent to native tuning on id, jv and su, while
native RFT tuning wins decisively on min (+6.6 over English, +6.4 over the
Indonesian pivot), on bjn (+5.5 / +3.5, provisional flag) and on ban
(+5.9 / +5.0, full member). The one pivot win
is su, where Indonesian-pivot tuning beats native by +2.6 (p_holm 0.021;
also significant under Holm-11 at 0.028).
Tier-1 adds that KTO and DPO-sigmoid beat RFT-SFT only on su, and DPO-discopop
loses to SFT on all four method languages.

## Key results

Primary family, GSM8K, primary base (Qwen/Qwen3.5-2B), backend sft, k=8,
TOST bound 3.0. Source: [results/tier0_pooled/tier0.md](results/tier0_pooled/tier0.md)
(Holm-7); bjn and ban rows from [results/tier2/tier2.md](results/tier2/tier2.md) (Holm-11).
All seven tier-0 verdicts stand under Holm-11, including the su pivot win (0.028).

| Eval lang | Native | Anchor (en) | Pivot (id) | Delta_en [95% CI] | Delta_id [95% CI] | Verdict |
|---|---|---|---|---|---|---|
| id | 0.687 | 0.696 | n/a | +0.85 [-0.60, +2.31] | n/a | equivalent |
| jv | 0.292 | 0.288 | 0.298 | -0.37 [-1.79, +1.03] | +0.56 [-0.82, +1.90] | equivalent / equivalent |
| su | 0.274 | 0.275 | 0.301 | +0.11 [-1.33, +1.58] | +2.63 [+0.80, +4.43] | equivalent / pivot wins (p_holm 0.021) |
| min | 0.367 | 0.301 | 0.303 | -6.58 [-8.24, -4.92] | -6.35 [-8.24, -4.47] | native wins / native wins |
| bjn (prov.) | 0.424 | 0.370 | 0.389 | -5.46 [-7.09, -3.85] | -3.53 [-5.18, -1.88] | native wins / native wins |
| ban | 0.264 | 0.206 | 0.214 | -5.85 [-7.15, -4.52] | -5.00 [-6.37, -3.64] | native wins / native wins |

Tier-1 methods vs RFT-SFT (exploratory; p_bh from the BH-24 discopop-inclusive
family; source: [results/tier1/tier1.md](results/tier1/tier1.md),
[results/tier1_discopop/tier1.md](results/tier1_discopop/tier1.md)):

| Method minus SFT | id | jv | su | min |
|---|---|---|---|---|
| KTO | -1.03 n.s. | -1.38 n.s. | +4.62 (p_bh < 0.0001) | -3.38 (SFT wins) |
| DPO-sigmoid | +0.28 n.s. | -2.13 (SFT wins) | +1.80 (p_bh 0.04) | -5.32 (SFT wins) |
| DPO-discopop | -2.14 | -5.70 | -2.48 | -8.37 (all lose, p_bh < 0.01) |

Tier-2 methods on bjn (separate BH-4 family): KTO ties RFT-SFT (-0.37,
p_bh 0.70) while SFT beats DPO-sigmoid by +4.77 (p_bh < 0.0001).

No detected English cost on any method arm at either tier (all en-cost
contrasts n.s.). E7 exposure check: 10/10 gaps qualify, language tau 1.0.

Pipeline: Adaption (data enhancement and translation) to HuggingFace Hub
(publish datasets and models) to Inspect AI (evals) to wandb (tracking), with
GPU compute on Modal (sft finetuning, NLLB, inference). Note: the pipeline and
matrix diagrams under `docs/diagrams/` still show the original S01 design
(AutoScientist backend, k=3); S01c as-built redraws are in preparation, so no
stale figure is embedded here.

## Research question

Holding base model, task content and pipeline fixed, which language of
finetuning data gives the best accuracy when a model is evaluated in Indonesian
or one of its regional languages: the target language itself, English,
Indonesian as a pivot, or a pool of all of them? The cross-language ordering is
reported with its covariates (exposure, translation quality, tokenizer
fertility). A claim that one language is a "smarter" medium is not estimable
with this design and is not made.

The proposal is [docs/research.md](docs/research.md), the pre-registered design
is [docs/methodology.md](docs/methodology.md) (frozen at `9bf22cb`, changes via
amendments in [docs/experiments.md](docs/experiments.md) only), the mechanics
are [docs/reproducibility.md](docs/reproducibility.md), and the literature
review is [docs/research/](docs/research/README.md).

## Series lineage (what actually ran)

| Series | Config | Outcome |
|---|---|---|
| S01 | `configs/series/s01_language_medium.yaml` | Design record only; managed backend unfundable, superseded 2026-12-05 |
| S01m | `configs/series/s01m_language_medium.yaml` | Bare-target format falsified (en 0.10 vs 0.797 base; medpool below chance); kept as evidence |
| S01a | `configs/series/s01a_language_medium.yaml` | Translated-style SFT harms dose-dependently (en 0.577, id 0.552); see [docs/recipe_report.md](docs/recipe_report.md) |
| S01b | `configs/series/s01b_language_medium.yaml` | Tier-0 COMPLETE k=3 (85/85); RFT traces neutralize harm; pooled rule revises k to 8 |
| S01c | `configs/series/s01c_language_medium.yaml` | Tier-0 k=8 COMPLETE (210/210 pooled); tier-1 scoped buy COMPLETE; tier-2 COMPLETE (bjn + discopop + ban matrix; Holm-11) |

All finetunes from S01m on run on the transparent `sft` backend (plain LoRA on
Modal, fixed seeds). Training data is RFT native traces (`-rft`) and RFT pairs
(`-rft-pairs`) sampled from the pinned primary base, never translated style.
Pinned bases: primary `Qwen/Qwen3.5-2B`, contrast
`meta-llama/Llama-3.2-3B-Instruct` (Phase 2 floor rule, [issue #63](https://github.com/sanggusti/qc_native_preference_tuning/issues/63)).

## Design in brief

Rows are finetuning conditions, columns are evaluation languages.
Every cell uses the same source items translated per language, the same base
model, the same pinned SFT recipe on RFT traces and a language-agnostic scorer.
(The S01 matrix figure in `docs/diagrams/` predates the S01c execution matrix
with the method block and k=8; redraw in preparation.)

Benchmarks: gsm8k (math, tier 0) first; medpool (medqa + medmcqa pool) is the
second benchmark by maintainer decision 2026-11-27 ([issue #62](https://github.com/sanggusti/qc_native_preference_tuning/issues/62)), but its
finetunes stay unbought after the M1 format gate failed on all four training
formats (best 0.584 vs the 0.626 bar; [T10](paper/tables/T10_medpool_m1_gate.md),
[F15](paper/figures/F15_medpool_m1_gate.png)); arc, mmlu and
humaneval are registered for a later series (see
[docs/benchmarks.md](docs/benchmarks.md)).
Languages: en (reference), id, jv, su, min in tier 0; bjn cleared tier 2 with a
provisional flag, ban cleared tier 2 as a full member, ace and bug floor-parked;
more through one registry file each.

A cell's tier is the maximum of its condition, benchmark and language tiers.
Tiers are bought in order after the go/no-go rule in `docs/methodology.md`
section 11. The planner derives every cell before any paid run:

```bash
uv run python -m pipeline.plan series=s01c_language_medium tier=0
uv run python -m pipeline.plan series=s01c_language_medium tier=0 format=commands stage=eval
```

![Serving and sweeping, as built](docs/diagrams/serving_flow.png)

*Figure: the as-built eval path. One capped GPU server per checkpoint, smoke
gate and resume markers, and the composer that turns exports into versioned
figures with provenance.*

## Setup

Prerequisites: [uv](https://docs.astral.sh/uv/), Python 3.12 (picked
automatically from `.python-version`; Hydra 1.3 breaks on 3.14 and the Modal
image builder supports 3.10 to 3.13 only), and `modal setup` once for GPU work
(profile `sanggusti` on this machine).

```bash
# Install (all extras; every stage needs them)
uv sync --extra training --extra modal --extra dev

# Verify: tests (live-API tests skip when keys are missing) and lint
uv run pytest
uv run ruff check .
```

Smoke an eval with no model and no Hub access (`dataset_path` is relative to
the task file; mockllm scores 0 by design, proving the path):

```bash
uv run inspect eval src/evals/tasks/translated_benchmark.py \
    --model mockllm/model -T benchmark=gsm8k -T language=id \
    -T dataset_path=../../../tests/fixtures/gsm8k_id_sample.jsonl --limit 2
```

### Environment

Status verified 2026-12-02; see AGENTS.md for the full notes. Loaded from
`.env` at repo root (`override=False`); tests load it via `tests/conftest.py`.

| Variable | Description | Status |
|----------|-------------|--------|
| `ADAPTION_API_KEY` | Adaption dataset ops and AutoScientist | set, working |
| `HF_TOKEN` | HuggingFace Hub datasets and models | set, working (`sanggusti`) |
| `WANDB_API_KEY` | Experiment tracking (`gustiwinata` / `qc_native_preference_tuning`) | set, working |
| `OPENAI_API_KEY` | Judge model / baseline | missing, add before judged evals |
| `ANTHROPIC_API_KEY` | Claude baseline (optional) | missing |

Modal authenticates via `~/.modal.toml`, and Modal jobs read cloud secrets
named `huggingface` and `wandb`, not the local `.env`. The
`MODAL_KEY`/`MODAL_SECRET` entries in `.env` are not read by any project code.
Paid compute is Modal plus Adaption only. Lightning AI is down; never route
work to Lightning/litai.

## Usage

```bash
# Expand a series into datasets, finetunes and eval cells (nothing is submitted)
uv run python -m pipeline.plan series=s01c_language_medium
uv run python -m pipeline.plan series=s01c_language_medium tier=0 format=commands stage=finetune

# Smoke the eval task, then evaluate a real checkpoint (smoke run first)
uv run inspect eval src/evals/tasks/translated_benchmark.py \
    --model hf/sanggusti/gsm8k-jv-s01c_language_medium-qwen35-2b-sft-r1 \
    -T benchmark=gsm8k -T language=jv --limit 20

# Translate a benchmark (needs ADAPTION_API_KEY; paid; smoke first)
uv run python -m pipeline.datagenerator.translate_benchmark \
    benchmark=gsm8k language=jv split=test max_rows=20

# Finetune on Modal (sft backend; preflight enforces tier/floor/naming)
uv run python -m pipeline.training.sft_finetune series=s01c_language_medium \
    benchmark=gsm8k base=primary language=jv replicate=1 \
    hub_model_id=sanggusti/gsm8k-jv-s01c_language_medium-qwen35-2b-sft-r1
```

See [docs/reproducibility.md](docs/reproducibility.md) for registries, naming
and every stage command. New language or benchmark: one registry file plus its
code in the series list (templates: `configs/language/_template.yaml`,
`configs/benchmark/_template.yaml`). Changing a constant means a new series
file, not an edit.

## Results in detail

Per-tier reports with provenance (re-run commands in each header):

- [results/tier0_pooled/tier0.md](results/tier0_pooled/tier0.md) (+
  [contrasts.png](results/tier0_pooled/contrasts.png)): pooled k=8 primary
  family, the headline table above.
- [results/tier1/tier1.md](results/tier1/tier1.md) (+
  [contrasts.png](results/tier1/contrasts.png)): KTO/sigmoid vs RFT-SFT and the
  E7 exposure check.
- [results/tier1_discopop/tier1.md](results/tier1_discopop/tier1.md) (+
  [contrasts.png](results/tier1_discopop/contrasts.png)):
  discopop loses on all four languages, no en-cost edge.
- [results/tier2/tier2.md](results/tier2/tier2.md) (+
  [contrasts.png](results/tier2/contrasts.png)): Holm-11 with bjn and ban;
  all seven tier-0 verdicts stand.
- [results/tier2_methods/tier2_methods.md](results/tier2_methods/tier2_methods.md) (+
  [contrasts.png](results/tier2_methods/contrasts.png)): bjn KTO ties SFT,
  SFT beats DPO-sigmoid, no en cost (BH-4); ban SFT beats KTO and
  DPO-sigmoid, no en cost (separate BH-4).
- [results/ban_pilot/ban_pilot.md](results/ban_pilot/ban_pilot.md): Balinese
  deviation pilot (k=1, descriptive only): +8.42 paired points over base,
  en regression n.s.; kept as the pilot record, superseded by the
  full-pin matrix in tier-2 (Holm-11).
- [results/baseline/baseline_table.md](results/baseline/baseline_table.md):
  nine-language base levels (gemma-3-4b probe) with exposure and fidelity
  figures; contrast-base levels in
  [results/baseline-contrast/](results/baseline-contrast/).
- [results/tier0/tier0.md](results/tier0/tier0.md): the k=3 precursor report
  with the pooled replicate rule (s_r 1.19) that set k=8.
- [results/recipe/](results/recipe/recipe_table.md) (+
  [docs/recipe_report.md](docs/recipe_report.md)): the SFT-harms dose ladder
  (base 0.797 to 1ep 0.682 to 3ep 0.577).
- [results/pro1/did.md](results/pro1/did.md): digit re-instantiation DiD;
  significant only on ace/bug (floor confounded), no contamination signal on
  high-resource languages.
- [results/vertical_slice/slice.md](results/vertical_slice/slice.md): en
  native +1.44 n.s., the first live slice that fixed the sweep runner.

Honest negatives, kept as evidence: S01m bare-target collapse (CoT and choice
format), S01a translated-style harm, the en KTO pilot that harms at 198 pairs,
GRPO-lite parked after 83 steps with no signal, ban methods losing to SFT
(KTO -3.97, DPO-sigmoid -4.66, both BH-significant), ace/bug floor-parked and
never sampled.

## Reproducibility

Pipelines are generic; experiments are configs. Three registries define an
experiment (`configs/language/`, `configs/benchmark/`, `configs/series/`), and
`src/utils/registry.py:expand_matrix` derives every name from the series
`naming` templates. No stage composes a name by hand.

Controlled constants per series: same bases, 1000 sampled train item ids
(`sampling_seed=47`; kept RFT rows vary by coverage, 395 to 914 per language),
pinned `autoscientist` and `sft` blocks, translation
settings, decoding (`temperature 0.0`, `max_tokens 2048`) and the `analysis`
block (equivalence bound 3.0, MDE 5.0, floor and ceiling rules). Dataset pins
live in `data/dataset_revisions.json`; eval revisions ride `-T
dataset_revision`.

Before any paid run, the AGENTS.md pre-flight checklist applies: config path,
dataset and model verification, `push_to_hub` target, wandb run naming,
cost/timeout, smoke first, tier and floor clearance.

## Artifacts

- HF collection (337 datasets and models with generated cards):
  [Indonesian Low Resource Native Preference Tuning](https://huggingface.co/collections/sanggusti/indonesian-low-resource-native-preference-tuning-6b22a1ea54927132396b5094)
- Datasets: `sanggusti/{benchmark}-{language}` plus `-rt`, `-pro1`, `-rft`,
  `-rft-pairs`, `-solutions` variants and `sanggusti/{benchmark}-all` pools
  (e.g. [sanggusti/gsm8k-jv](https://huggingface.co/datasets/sanggusti/gsm8k-jv))
- Models:
  `sanggusti/{benchmark}-{train_language}-{series}-{base}{backend_slug}-r{replicate}`
  (e.g. [gsm8k-jv-s01c-qwen35-2b-sft-r1](https://huggingface.co/sanggusti/gsm8k-jv-s01c_language_medium-qwen35-2b-sft-r1),
  [gsm8k-su-s01c-qwen35-2b-kto-r1](https://huggingface.co/sanggusti/gsm8k-su-s01c_language_medium-qwen35-2b-kto-r1))
- Tracking: [wandb project `qc_native_preference_tuning`](https://wandb.ai/gustiwinata/qc_native_preference_tuning)
  (entity `gustiwinata`; public visibility unverified), run names
  `{stage}-{benchmark}-{language}-{condition}-{base}-r{replicate}`
- Spend: `data/modal_spend.json` ($224.18 of the $280 cap across 314 jobs);
  per-phase actuals in [docs/experiments.md](docs/experiments.md)

Per-model training loss is unavailable (no finetune run reached wandb with
loss curves); cards omit it rather than invent it. The artifacts ledger is
[docs/experiments.md](docs/experiments.md) section 5.

## Project structure

```text
qc_native_preference_tuning/
├── configs/                   # YAML configuration
│   ├── language/              # language registry, one file per language
│   ├── benchmark/             # benchmark registry, one file per standard task
│   ├── series/                # experiment series with pinned constants
│   ├── *.yaml                 # per-run stage schemas at root: plan, translate_benchmark,
│   │                          # autoscientist_finetune, sft_finetune, derive_split,
│   │                          # eval_sweep, calibrate_flores, review_kit, modal_rates
│   └── datagenerator/, evals/, covariates/, modal_runner/  # stage-level templates
├── pipeline/                  # end-to-end pipeline runners
│   ├── plan.py                # expands a series into its matrix and commands
│   ├── preflight.py           # tier/floor/name gate enforced by training stages
│   ├── covariates/            # Phase 0 covariate scripts (fertility, bits/byte, similarity)
│   ├── datagenerator/         # translation, gate, derived splits, pooling, review kit
│   ├── evals/                 # eval sweep runners (serve + run cells + tier reports)
│   ├── training/              # finetuning stages (sft, preference KTO/DPO, GRPO-lite)
│   ├── modal_runner/          # Modal cloud launcher (NLLB, inference, budget)
│   └── cards/                 # Hub card generator for datasets and models
├── src/                       # core library
│   ├── analysis/              # logs, inference, equivalence, report
│   ├── evals/tasks/           # Inspect tasks (translated_benchmark, multilingual_qa)
│   ├── prompts/               # judge and task prompt templates
│   ├── models/                # model loading utilities
│   └── utils/                 # registry loader, tracking, data helpers
├── tests/                     # pytest suite (no-network tests plus live smoke tests)
├── results/                   # versioned tier reports, tables, figures, provenance.json
└── docs/                      # proposal, methodology, reproducibility, literature, diagrams
```

## Citation

If you use the datasets, models or design, cite this repository:

```bibtex
@software{native_preference_tuning,
  author = {Winata, Gusti Triandi},
  title = {Native Preference Tuning: which language should be the medium of finetuning for Indonesian and its regional languages?},
  year = {2026},
  url = {https://github.com/sanggusti/qc_native_preference_tuning}
}
```

Machine-readable citation: [CITATION.cff](CITATION.cff). Paper BibTeX and DOI
to follow with the preprint.

## References

Tools: [Inspect AI](https://inspect.aisi.org.uk/),
[Adaption SDK](https://docs.adaptionlabs.ai/). Benchmarks and resources: GSM8K,
MGSM, FLORES-200, NusaX, Belebele. Methods used here: RFT (Yuan et al.,
[arXiv:2308.01825](https://arxiv.org/abs/2308.01825)), KTO (Ethayarajh et al.,
[arXiv:2402.01306](https://arxiv.org/abs/2402.01306)), DPO-discopop and
DPO-sigmoid variants with the DPO-on-math fix (Pal et al.,
[arXiv:2402.13228](https://arxiv.org/abs/2402.13228)), GRPO-lite pilot (Shao et
al., [arXiv:2402.03300](https://arxiv.org/abs/2402.03300)). Framing:
latent-English internals (Wendler et al.,
[arXiv:2402.10588](https://arxiv.org/abs/2402.10588)), NusaWrites lexicon
overlap (Cahyawijaya et al.,
[arXiv:2309.10661](https://arxiv.org/abs/2309.10661)), Qwen3 recipe
([arXiv:2505.09388](https://arxiv.org/abs/2505.09388)). Full survey with
credited figures: [docs/research/](docs/research/README.md).

## License

MIT, (c) 2026 Gusti Triandi Winata. See [LICENSE](LICENSE).

## Contact

Maintainer: Gusti Triandi Winata (`sanggusti` on GitHub and HuggingFace,
`gustiwinata` on wandb). Issues and PRs welcome; design changes land as
amendments in [docs/experiments.md](docs/experiments.md), never as edits to
the frozen [docs/methodology.md](docs/methodology.md).
