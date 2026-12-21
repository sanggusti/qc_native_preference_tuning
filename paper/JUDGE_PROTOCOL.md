# Judge protocol (paper)

Pinned judge for every paper asset that needs one: gate triage at scale,
the judge-labeled clean-subset sensitivity analysis, and any judged
secondary metric. Methodology section 6 pins the model; this file pins
the serving, validation, sampling, cost, and submit command.

## 1. Chosen judge and runners-up

| Role | Model | Why / why not |
|---|---|---|
| Pinned judge | `google/gemma-4-12B-it` on one Modal L40S 48GB via vLLM | 12B dense, 256K context, Apache-2.0, ungated, vLLM-supported, 140+ pretraining languages; bf16 fits one L40S natively so the gate stays free of quantization effects (`docs/research/6_model_landscape.md`, `configs/datagenerator/gate.yaml:60`, methodology s6) |
| Fallback 1 | `Qwen/Qwen3.5-9B` | 201 languages, thinking disable-able for clean JSON, bf16 fits even an A10G; loses on reasoning depth for span annotation (9B vs 12B) at judge-batch sizes where the cost gap is cents |
| Fallback 2 | `mistralai/Mistral-Small-3.2-24B-Instruct-2506` FP8 | Only candidate with card-declared `id`/`ms` support; FP8 smoke passed 2026-12-20 (24/24 valid, mean esa 90.8 vs 12B's all-100, ~6.6 s/call, $0.14; `paper/JUDGE_SMOKE.md` 24B section). Proposed pin change in Appendix B (PENDING): span shim DONE 2026-12-20 (`review_import.normalize_spans`); still blocked on the Appendix A echo guard (blind spot persists at 24B) and the section-2 probe re-run with the 24B judge |
| Rejected | `openai/gpt-oss-20b` | No multilingual claims on the card plus harmony-format harness friction |
| Rejected | Qwen2.5-7B, 27B+ dense, 671B MoEs | Superseded / no bf16 fit / API scale only |

Servability evidence for the pin (all on disk, no assumptions):

- Hub API returns 200 for `google/gemma-4-12B-it` (checked 2026-12-18).
- Prior L40S serves of exactly this id: 16 ledger entries, $1.18 total,
  jobs `solutions-gsm8k-{id,jv,su,min}` as `modal-vllm/google/gemma-4-12B-it`
  (`data/modal_spend.json`).
- Serve path is `pipeline/evals/serve_modal.py` (vLLM OpenAI-compatible
  `/v1`) with `QC_SERVE_MODEL_ID` + `QC_SERVE_GPU=L40S`; the judge client
  is `gate.openai_judge_fn` (`pipeline/datagenerator/gate.py:370`).
- This task's smoke re-proves the path end to end; see
  `paper/JUDGE_SMOKE.md`.

## 2. Validation recipe (before any paper use)

No judge-labeled number enters the paper before the human probe below
passes. Tooling exists and is tested (`review_export.py`,
`review_import.py`, `tests/test_review_kit.py`); annotators do not exist
yet (review never run per `docs/experiments.md:210` and
`paper/MANIFEST.md`), so recruitment is the gating item, not GPU.

1. Sample: 50 rows x 2 native annotators on `id` + `min`
   (Indonesian plus Minangkabau, the decisive low-exposure language;
   Banjarese is the alternate if Minangkabau annotators are
   unavailable), drawn as methodology s6 step 4 (top-risk + shared
   random ids), seed 47, guideline `docs/annotation_guideline.md`.
   n = 50 per language bounds the Pearson 95% interval to about
   +/-0.2 near r = 0.7: enough to separate adoption (r >= 0.7) from
   useless (r <= 0.4), not enough to rank close judges.
2. Judge the same rows with the frozen gate prompt
   (`configs/datagenerator/gate.yaml:64`), temperature 0, seed 47; log
   the endpoint URL per run (methodology s6 requirement).
3. Human-human first: annotator pair must reach kappa >= 0.7 on
   answer_preserved per language, else the guideline is revised and
   the probe re-runs. Disagreements are resolved by consensus
   discussion; rows still unresolved (< 5% expected) are excluded
   from the agreement calc with the count reported.
4. Agreement: Pearson r on esa_score vs mean human esa via
   `review_import.pearson_r`, Cohen kappa on answer_preserved via
   `review_import.cohen_kappa`, each computed PER LANGUAGE (pooled
   agreement can hide a low-resource failure). Span-level F1:
   exact-offset match F1 primary, character-overlap >= 50% F1
   secondary, severity unweighted (the 12B judge emits bare pairs;
   update to the tolerant shim on Appendix-B adoption); NOT in
   `review_import.py`, computed ad hoc. The judge/human comparison
   needs a span-normalization shim first: wrap each bare `[start,
   end]` pair as `{start, end, severity: "major", category: "other",
   note: "judge-bare-span"}` (see `paper/JUDGE_SMOKE.md` finding 2).
5. Bias controls (multilingual judges overestimate low-resource quality,
   methodology s6): per-language leniency gap (mean judge esa minus mean
   human esa); answer_preserved confusion vs humans; seeded
   wrong-register items for jv/su and Indonesian-leakage items for min
   to check the judge catches the pinned failure modes.
6. Adoption bar (proposed here, not pre-registered), applied PER
   LANGUAGE: Pearson >= 0.7 AND kappa >= 0.6 AND leniency gap <= 10
   points on BOTH probe languages. Below bar on either: report the
   probe as a negative result, fall back to Fallback 1, do not scale.

Scope guard (methodology s6 + `docs/experiments.md` amendments):
AUGMENT ONLY, never replace. The judge triages and explains; it never
accepts a row alone. The judge-labeled clean subset is a marked
sensitivity analysis with its own text in `docs/experiments.md`;
`docs/methodology.md` is untouched.

## 3. Sampling plan

Full sweep = gate step-3 triage on the gsm8k test split (n = 1319 per
language, verified on `sanggusti/gsm8k-id`) for the 5 paper languages
`id jv su min bjn`:

| Cells | Items per cell | Total calls | Justification |
|---|---|---|---|
| 5 languages x gsm8k test | ~262 (bottom risk decile 131 + 10% random 131, seed 47) | ~1310 | Fixed by methodology s6 and `gate.run_judge`; no full-split judging because the judge cannot accept rows alone |

Out of scope for this sweep: judged secondary eval metrics
(`model_graded_qa` is not wired into `translated_benchmark.py`, the
primary task; wiring it is a task change, not a judge call), any
rerun of the human 150-item review (separate recruitment track), and
training-split triage (methodology s6 step 3 asks 100 random + bottom
5% on train too; deferred as a limitation — the paper's judge use is
the test-split sensitivity analysis, so this sweep covers test only).

Clean-subset power note: at n ~ 262 per language the paired MDE is
about 7-10 points (same methodology 10.5 scaling as the ledgered
medpool n = 250 row: 6.9/7.9/9.7 at q = 0.15/0.20/0.30,
`docs/experiments.md:169`), so the clean-subset sensitivity analysis
is directional-only; it cannot overturn a null or confirm equivalence.

## 4. Cost estimate vs measured headroom

Ledger state 2026-12-20 (two routes agree: direct sum and
`python -m pipeline.modal_runner.budget status`): $224.60 of the $280
cap across 316 jobs (both judge smokes included), headroom $55.40.
Split: A100 $209.69, A10G $13.30, L40S $1.60. Rates are operator
estimates (`configs/modal_rates.yaml`, L40S $0.95/hr); re-verify
against modal.com/pricing before the sweep.

Measured sweep estimate (smoke 2026-12-18, `paper/JUDGE_SMOKE.md`):
cold start 361 s (~$0.10); main batch 0.82 s/call, so 1310 calls cost
~18 min warm (~$0.28) for a ~$0.40 total. BUT a second batch showed
~87 s/call unexplained (see smoke finding 3); at that rate the sweep
would take ~31 h and breach every cap, so the sweep is blocked until
the variance is explained (or bounded with a threaded caller +
per-call timeout and a re-measured rate). Do not submit the sweep if
the re-measured estimate passes the $5 sweep cap ($45+ buffer kept
regardless).

24B alternative (smoke 2026-12-20, `paper/JUDGE_SMOKE.md`): cold
start 280 s (~$0.08); main batch mean 6.6 s/call with explained
(output-length-driven) latency, so 1310 calls cost ~2.4 h warm
(~$2.30) for a ~$2.40 total, inside the $5 sweep cap. No 87 s/call
anomaly was seen, but the threaded caller + per-call timeout
requirement stands. The $2 triage sub-cap below does not cover the
24B sweep; re-split caps on adoption (proposal: triage $3, sweep
$5 unchanged).

Caps for the judge track: smoke $0.50, probe $1, triage $2, sweep $5;
hard total cap $10.

## 5. Exact submit command (full judged sweep)

Prerequisites: the section-2 probe passed, rates re-verified, GlotLID
file at `data/glotlid/model_v4_small.ftz` (in repo), `OPENAI_API_KEY`
set to a dummy (vLLM ignores it; the client requires the var).

The gate caller must use a threaded caller with per-call timeout and
retries (the `openai_translate_fn` pattern in
`pipeline/datagenerator/translate_benchmark.py`), because the smoke
showed ~87 s/call on one batch vs 0.82 s/call on the main batch
(`paper/JUDGE_SMOKE.md` finding 3) and `gate.openai_judge_fn` has no
timeout today. Until the variance is re-measured, hours below come
from the CONSERVATIVE rate and intentionally trip the $5 sweep cap:
the sweep stays blocked by design.

```bash
# 1. Budget gate (refuses if the planned hours breach the cap).
# 1310 calls at the conservative 87 s/call ~= 32 h; use --hours 34.
# After re-measurement explains the variance, --hours 1 (good rate).
uv run python -m pipeline.modal_runner.budget check --gpu L40S --hours 34

# 2. Serve the pinned judge (one container; 6h hard timeout).
QC_SERVE_MODEL_ID=google/gemma-4-12B-it QC_SERVE_GPU=L40S \
  MODAL_IMAGE_BUILDER_VERSION=2025.06 \
  modal deploy pipeline/evals/serve_modal.py

# 3. Resolve the endpoint.
ENDPOINT=$(uv run python -c \
  "from pipeline.evals.serve_modal import tunnel_url; print(tunnel_url())")

# 4. Gate step-3 triage per paper language (source_dataset is required:
#    without it the judge prompt ships an empty English source).
for L in id jv su min bjn; do
  OPENAI_API_KEY=EMPTY uv run python -m pipeline.datagenerator.gate \
    language=$L input_dataset=sanggusti/gsm8k-$L \
    source_dataset=sanggusti/gsm8k-en \
    lid_model_path=data/glotlid/model_v4_small.ftz \
    judge_base_url=$ENDPOINT/v1
done

# 5. Stop the server immediately, then ledger the measured wall time.
modal app stop qc-native-preference-eval -y
uv run python -m pipeline.modal_runner.budget record \
  --gpu L40S --seconds <WALL_SECONDS> \
  --job judge-sweep-gsm8k-5lang --model modal-vllm/google/gemma-4-12B-it
```

Each gate run writes `data/gate/gate-gsm8k-<lang>-test.json`
(`judge_scores` key) and logs a wandb run
`datagen-gate-gsm8k-<lang>-test` with the resolved config. Amend
`docs/experiments.md` with the run ids and spend before any paper use.

## Appendix A. Proposed methodology amendment (PENDING, not adopted)

Status: draft. Adopt by recording it in `docs/experiments.md`
amendments with a date; `docs/methodology.md` itself stays frozen.

> Gate prompt v1.1 (echo guard): the frozen judge prompt
> (`configs/datagenerator/gate.yaml:64`) scores an untranslated echo
> (translation identical to the English source) at 100
> (`paper/JUDGE_SMOKE.md` control 1). Rows identical to source are
> already blocked upstream by the step-1 echo check, so triage
> ranking is unaffected; but any judge-labeled clean subset would
> inherit the blind spot. Proposed: append one guard sentence to the
> prompt ("If the translation is identical to the English source,
> score 0 and span the whole translation") and re-run the 4 smoke
> controls plus the section-2 probe before any paper use. No other
> prompt change; temperature, seed, and schema unchanged.

## Appendix B. Proposed methodology amendment (PENDING, not adopted)

Status: draft. Adopt by recording it in `docs/experiments.md`
amendments with a date; `docs/methodology.md` itself stays frozen.
`configs/datagenerator/gate.yaml` keeps the 12B default until
adoption; every 24B run passes the judge explicitly
(`judge_model` + `judge_base_url`).

> Judge pin change (12B bf16 -> 24B FP8): replace the pinned judge
> `google/gemma-4-12B-it` (methodology s6) with
> `mistralai/Mistral-Small-3.2-24B-Instruct-2506` served with vLLM
> online FP8 (`--quantization fp8` via `QC_SERVE_EXTRA_ARGS`) on one
> Modal L40S. Evidence: 2026-12-20 smoke on the same 20 rows + 4
> controls as the 12B smoke, 24/24 valid JSON, cold start 280 s,
> per-call min 0.8 / p50 6.1 (upper-median; interpolated 6.0) /
> max 15.4 s, main esa 80-95
> (mean 90.8) vs the 12B's twenty 100s, controls echo 100 /
> truncated 0 / numbers 70 / normal 85 (`paper/JUDGE_SMOKE.md` 24B
> section, wandb `judge-smoke-gsm8k-id-mistral24B-fp8`, ledger
> `judge-smoke-gsm8k-id-mistral24B-fp8` $0.14). Rationale: the only
> candidate with card-declared `id`/`ms` support, Apache-2.0,
> ungated, natively vLLM-supported, and more discriminating on
> clean rows. FP8 caveat retired 2026-12-20: the bf16 reference
> (`--dtype bfloat16` on A100-80GB, same 24 calls) agrees 19/20
> esa rows with no systematic shift and comparable normalized
> span quality (44/45 vs 50/51 resolve), so FP8 stays an
> acceptable sweep vehicle (`paper/JUDGE_SMOKE.md` bf16 section,
> wandb `judge-smoke-gsm8k-id-mistral24B-bf16`, $0.30).
> Cost: sweep re-estimate ~$2.40 (1310 calls x ~6.6 s), inside the
> $5 sweep cap; re-split triage $2 -> $3 on adoption. Adoption
> requires, in order: (1) the Appendix A echo-guard prompt change
> (the blind spot persists at 24B: echo scores 100); (2) a tolerant
> span-normalization shim for the 24B's dict-shaped, inconsistent
> spans (only 1/24 responses match bare `[start, end]`) (DONE
> 2026-12-20: `review_import.normalize_spans`, 50/51 FP8 smoke
> spans resolve, tests in `test_review_kit.py`); (3) the
> section-2 probe re-run with the 24B judge passing the adoption
> bar on both probe languages. Serve command on adoption:
> `QC_SERVE_MODEL_ID=mistralai/Mistral-Small-3.2-24B-Instruct-2506
> QC_SERVE_GPU=L40S QC_SERVE_EXTRA_ARGS='--quantization fp8'
> MODAL_IMAGE_BUILDER_VERSION=2025.06 modal deploy
> pipeline/evals/serve_modal.py`; gate runs add
> `judge_model=mistralai/Mistral-Small-3.2-24B-Instruct-2506
> judge_base_url=$ENDPOINT/v1`.
