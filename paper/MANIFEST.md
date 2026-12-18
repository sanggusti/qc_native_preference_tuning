# Paper assets manifest

Built by `paper/build_assets.py` (run: `uv run python paper/build_assets.py`).
Every number is parsed from a committed source at build time; nothing is
hand-copied. Reader labels follow `paper/GLOSSARY.md`. Figures ship as
300 dpi PNG + PDF pairs; captions live in `paper/figures/CAPTIONS.md`.
Booktabs `.tex` versions ship next to T1-T7 and T9 (T8 pending ships
none). Wide figures (F1, F5, F7, F11) are drawn for double-column
(`figure*`) placement; the rest fit a single column. No paid runs were
submitted for these assets.

## Tables (`paper/tables/`)

| Artifact | Source | Limitation |
|---|---|---|
| T1_baseline_levels.md | results/baseline/baseline_table.md:3-11, results/baseline-contrast/baseline_table.md:3-11, results/baseline*/floor.md, configs/series/s01_language_medium.yaml base_models | Baseline primary base (Gemma 3 4B) differs from the finetuned-phase primary (Qwen 3.5 2B); noted in-table |
| T2_primary_family_tier0.md | results/tier0_pooled/tier0.md:26-32 (family), :34-40 (replicate rule) | 7 contrasts (registered 15 shrank: ace/bug floor-parked, ban parked, bjn in T3); English rows are ceiling-limited |
| T3_primary_family_tier2.md | results/tier2/tier2.md:33-41, :7-9 (parked/provisional flags) | Banjarese rides a provisional translator (chrF 45.4); flagged in-table |
| T4_method_efficacy.md | results/tier1_discopop/tier1.md:37-48, results/tier2_methods/tier2_methods.md:21-22 | Exploratory BH, not confirmatory; Banjarese rows flagged (provisional translator; separate BH family) |
| T5_english_cost.md | results/tier1_discopop/tier1.md:49-60, results/tier2_methods/tier2_methods.md:23-24 | All 14 nulls; absence of evidence, not evidence of zero cost; Banjarese rows flagged as in T4 |
| T6_contamination_did.md | results/pro1/did.md:7-22, docs/baseline_report.md (interpretation), results/pro1/coverage.md:32 (MDE) | n ~ 240 detects only large effects (MDE ~8 pts); ace/bug rows floor/noise-confounded |
| T7_recipe_dose_response.md | results/recipe/recipe_table.md:3-13, results/recipe/flips.md:3-10, docs/recipe_report.md:1-4 (arm definitions) | Pilot evidence (mostly r1 + deviations); answer-only arm is n=50 on gsm8k |
| T8_regression_native_did_PENDING.md | PLACEHOLDER: no source yet (flagged INTERNAL, not for publication) | BLOCKED on analysis (zero-GPU): Reg(L) + native DiD from existing logs/s01c_language_medium + sanggusti/gsm8k-*-pro1 flags; helpers pipeline/evals/pro1_did.py, src/analysis/inference.py |
| T9_exposure_consistency.md | results/tier1_discopop/tier1.md:83-96 (gaps, verdict, tau; identical gaps in results/tier1/tier1.md:69-84) | Verdict is sign/rank only; exposure and tokenizer stay confounded |
| QUALITATIVE.md | logs/s01c_language_medium full .eval logs + export.json (verdicts cross-checked) | 9 examples: 6 paired wins, output-language convergence, pro1 pair, cap note |
| REFERENCES.md | arXiv ids grepped in-repo (pointers per entry) | "Standard" entries re-verify before submitting |

## Figures (`paper/figures/`, PNG + PDF)

| Artifact | Source | Limitation |
|---|---|---|
| F1_as_run_design | Redrawn (docs/diagrams/language_medium_design.* is stale: tier text contradicts as-run) | Schematic, not data; reader labels (no tier/k/DiD/E7 jargon); top row runs left to right |
| F2_primary_family_tier0 | results/tier0_pooled/tier0.md:26-32 (replaces results/tier0_pooled/contrasts.png red/green) | Grey band + dark zero line per accessibility plan |
| F3_primary_family_tier2 | results/tier2/tier2.md:33-41 | Banjarese starred (provisional translator) |
| F4a_method_efficacy | results/tier1_discopop/tier1.md:37-48 + results/tier2_methods/tier2_methods.md:21-22 | Two panels split by BH family (24-contrast core panel + separate Banjarese panel); filled = BH-significant, decoded in-figure |
| F4b_english_cost | results/tier1_discopop/tier1.md:49-60 + results/tier2_methods/tier2_methods.md:23-24 | All open markers (BH-null) |
| F5_exposure_gsm8k | data/covariates/bits_per_byte.json + fertility.json, results/baseline/baseline_table.md, results/baseline/flores_quality.md | English has no translator chrF (grey star); viridis kept; ace/bug + bjn/min overlaps fixed with manual offsets |
| F6_baseline_levels | results/baseline/baseline_table.md + results/baseline-contrast/baseline_table.md (gsm8k rows) | Plain-word floor/ceiling labels; medpool panel not built (single-benchmark paper scope pending owner call) |
| F7_discordance_gsm8k | results/baseline/pairs-gsm8k.md (36 pairs) | Symmetric heatmap; diagonal is 0 by construction |
| F8_contamination_did | results/pro1/did.md:7-14 | Same caveats as T6 |
| F9_pro1_pipeline | results/pro1/coverage.md:7-15 (English counts + cross-language solved range) | English counts shown; other languages differ by a few items |
| F10_recipe_dose_response | results/recipe/recipe_table.md:3-6 | gsm8k-en only; id pilot rows live in T7 |
| F11_recipe_flips | results/recipe/flips.md (4 headline rows) | Accessible palette (orange/blue, not red/green); medpool r2 row omitted (mirrors r1) |
| CAPTIONS.md | Written for the stems above | Each caption states n, scorer/interval, and the takeaway |

## Deliberately not built (per plan OUT list + audit)

- results/tier0/*, results/tier1/*: superseded by tier0_pooled / tier1_discopop.
- results/vertical_slice/*: pipeline validation, explicitly non-findings.
- results/baseline/scorer-gap-gsm8k.png: null result, one sentence in text.
- results/*/cost.md, results/*/provenance.json: cited in data-availability, not published.
- results/baseline/fidelity.png: needs GlotLID export scrape + relabel; no-cost future work.
- results/pro1/{coverage,freshness,magnitude,words}.png: appendix diagnostics; need relabel + captions (future work, inputs in results/pro1/*.md).
- docs/diagrams/{pipeline_flow,serving_flow}.*: implementation/ops detail, excluded.
- docs/diagrams/*.drawio unrendered + docs/research/figures/*: stale/out-of-scope or third-party (copyright); redraw or permission required.
- docs/diagrams/confound_structure.*: methods DAG kept as-is for now; needs caption + colorblind-safe legend recode before print.
- Judge-dependent assets (clean-subset contrasts, judged secondaries, gate triage at scale): blocked on judge data (50-row human probe first); no paid runs submitted.

## Known limitations of this asset set

- Single benchmark (GSM8K): tier-3 medpool finetunes blocked (no viable training format; S01m criterion-1 failed).
- No human review has run: translation-limited subset analysis pending; bjn/bug translators provisional.
- H6 platform independence deferred (0 sft_check cells): all finetuned effects are conditional on the sft/LoRA backend.
- Pooled arm (H3/MathOctopus replication) never bought; -nllb splits never built.
- Primary-base split across phases (see T1 note and GLOSSARY).
- RFT-repair trajectories stay ledger-only (docs/experiments.md 2026-12-06
  approach-A2 row; no results/ artifact): cited from the ledger, not tabulated.
