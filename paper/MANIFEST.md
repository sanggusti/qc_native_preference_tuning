# Paper assets manifest

Built by `paper/build_assets.py` (run: `uv run python paper/build_assets.py`).
Every number is parsed from a committed source at build time; nothing is
hand-copied. Reader labels follow `paper/GLOSSARY.md`. Figures ship as
300 dpi PNG + PDF pairs; captions live in `paper/figures/CAPTIONS.md`.
Booktabs `.tex` versions ship next to T1-T10. Style: 3.5in single-column / 7.2in double-column widths (standard
widths; the venue template is not pinned yet), DejaVu Sans 10 bold
titles / 9 axes / 8 ticks / 7-8 annotations / 11 bold panel letters,
Okabe-Ito accents, single-hue Blues sequential maps, y-only light grids,
legends outside the data area, no in-figure design subtitles (the design
cell lives in the caption). Double-column (`figure*`) figures: F1-F8,
F11-F15; single-column: F9, F10. No paid runs were submitted for these
assets.

## Tables (`paper/tables/`)

| Artifact | Source | Limitation |
|---|---|---|
| T1_baseline_levels.md | results/baseline/baseline_table.md:3-11, results/baseline-contrast/baseline_table.md:3-11, results/baseline*/floor.md, configs/series/s01_language_medium.yaml base_models | Baseline primary base (Gemma 3 4B) differs from the finetuned-phase primary (Qwen 3.5 2B); noted in-table |
| T2_primary_family_tier0.md | results/tier0_pooled/tier0.md:26-32 (family), :34-40 (replicate rule) | 7 contrasts (registered 15 shrank: ace/bug floor-parked, ban parked, bjn in T3); English rows are ceiling-limited |
| T3_primary_family_tier2.md | results/tier2/tier2.md:34-44, :7 (provisional flag) | Banjarese rides a provisional translator (chrF 45.4); flagged in-table. Balinese joins as a full member (Holm-11) |
| T4_method_efficacy.md | results/tier1_discopop/tier1.md:37-48, results/tier2_methods/tier2_methods.md:24-27 | Exploratory BH, not confirmatory; Banjarese rows flagged (provisional translator; separate BH family), Balinese rows flagged (separate BH family) |
| T5_english_cost.md | results/tier1_discopop/tier1.md:49-60, results/tier2_methods/tier2_methods.md:28-31 | All 16 nulls; absence of evidence, not evidence of zero cost; Banjarese/Balinese rows flagged as in T4 |
| T6_contamination_did.md | results/pro1/did.md:7-22, docs/baseline_report.md (interpretation), results/pro1/coverage.md:32 (MDE) | n ~ 240 detects only large effects (MDE ~8 pts); ace/bug rows floor/noise-confounded |
| T7_recipe_dose_response.md | results/recipe/recipe_table.md:3-13, results/recipe/flips.md:3-10, docs/recipe_report.md:1-4 (arm definitions) | Pilot evidence (mostly r1 + deviations); answer-only arm is n=50 on gsm8k |
| T8_regression_native_did.md | results/tuned_checks/tuned_checks.md (Reg/Reg_B rows 11-16, drop-DiD rows 22-27) | Twin-pooled r1-r8 (tier-0 r1-r3 from s01b); reader labels; untuned-base legs are single Qwen runs; the symmetric tuned DiD needs un-run tuned-on-en-pro1 cells, table reports the computable half |
| T9_exposure_consistency.md | results/tier1_discopop/tier1.md:83-96 (gaps, verdict, tau; identical gaps in results/tier1/tier1.md:69-84) | Verdict is sign/rank only; exposure and tokenizer stay confounded |
| T10_medpool_m1_gate.md | results/medpool_m1/medpool_m1.md:5-13 (ladder rows; SHAs in results/medpool_m1/provenance.json) | Train rows/losses are ledger constants cited in the source; gate bar 0.626 = base 0.576 + 0.05 MDE (criterion 1, benchmarks.md section 4; derivation recipe_report.md section 3); base row is the ungated reference |
| QUALITATIVE.md | logs/s01c_language_medium full .eval logs + export.json (verdicts cross-checked) | 11 examples: 8 paired wins, output-language convergence, pro1 pair, cap note |
| results/ban_pilot/ban_pilot.md (report only, no figure) | logs/s01c_language_medium/gsm8k/ban/native_dev_pilot + base + en/regression_dev_pilot-ban exports and .evals, results/tier2/tier2.md en row, configs/series/s01c_language_medium.yaml pins; built by pipeline/evals/ban_pilot_report.py | SUPERSEDED by the full-pin matrix (2026-12-20): kept as the pilot record. Pilot was single replicate (r1, below-pin data), descriptive only; the matrix puts ban in Holm-11 as a full member |
| REFERENCES.md | arXiv ids grepped in-repo (pointers per entry) | "Standard" entries re-verify before submitting |

## Figures (`paper/figures/`, PNG + PDF)

| Artifact | Source | Limitation |
|---|---|---|
| F1_as_run_design | Numbered stages parsed: test n + replicate count from results/tier2/tier2.md, language count from results/baseline/baseline_table.md, base count from configs/series/s01_language_medium.yaml, solved range from results/pro1/coverage.md (docs/diagrams/language_medium_design.* is stale: tier text contradicts as-run) | Schematic; reader labels (no tier/k/DiD/E7 jargon); stages 1-4 run left to right; "8 reps" shortens "8 replicates" for box width |
| F2_primary_family_tier0 | results/tier0_pooled/tier0.md:26-32 (replaces results/tier0_pooled/contrasts.png red/green) | Grey band + dark zero line per accessibility plan; filled = Holm-different, decoded in-figure |
| F3_primary_family_tier2 | results/tier2/tier2.md:34-44 | Banjarese starred (provisional translator); Balinese unstarred full member; marker fill follows F2 |
| F4_methods | results/tier1_discopop/tier1.md:37-60 + results/tier2_methods/tier2_methods.md:24-31 (merges the retired F4a/F4b stems into one (a)/(b) figure with shared rows) | Core band under one 24-contrast BH family, tier-2 band under one BH-4 family per language; filled = BH-significant, decoded in-figure; (b) is all-null |
| F5_exposure_gsm8k | data/covariates/bits_per_byte.json + fertility.json, results/baseline/baseline_table.md, results/baseline/flores_quality.md | English has no translator chrF (grey star); single-hue Blues scale (higher chrF darker); haloed labels with manual offsets |
| F6_baseline_levels | results/baseline/baseline_table.md + results/baseline-contrast/baseline_table.md (gsm8k rows) | Both bases confirmed present in every language (wide jv/su/min gaps once read as missing markers); faint connectors pair the bases; medpool panel not built (single-benchmark paper scope pending owner call) |
| F7_discordance_gsm8k | results/baseline/pairs-gsm8k.md (36 pairs) | Symmetric heatmap; diagonal is 0 by construction; Blues map with luminance-ruled cell text, grid off |
| F8_contamination_did | results/pro1/did.md:7-14 | Same caveats as T6; filled = BH-significant, decoded in-figure |
| F9_pro1_pipeline | results/pro1/coverage.md:7-15 (groups) + :21-29 (reason breakdown); stage arithmetic asserted (1319 = 239 + 731 + 0 + 349 for English) | Vertical funnel; English counts shown, cross-language ranges parsed; old "731 screened" wording was ambiguous (731 are dropped, 588 kept) |
| F10_recipe_dose_response | results/recipe/recipe_table.md:3-6 | gsm8k-en only; id pilot rows live in T7; y starts at 0.5 (caption notes it); star = low-LR deviation |
| F11_recipe_flips | results/recipe/flips.md (4 headline rows) | Shares (not counts), so the medpool n=250 arm is comparable; medpool r2 row omitted (mirrors r1) |
| F12_replicate_spread | 136 export.json cells (logs/s01b_language_medium + logs/s01c_language_medium gsm8k primary-r1..r8; n=1319 asserted per cell) | Jittered dots + cell-mean diamonds; twin-pooled r1-r3 ride the s01b tree (see tier2 provenance) |
| F13_rft_coverage | Row counts from data/rft/gsm8k-*-train-rft{,-pairs}.jsonl; pins from configs/series/s01c_language_medium.yaml (sft/pref min_coverage x 1000-row pool per docs/experiments.md ledger rows 105/107) | Red edges flag below-pin bars (names in caption, parsed at build time); pool size is a cited constant, asserted as an upper bound |
| F14_tuned_levels | results/tier2/tier2.md:11-28 (cell means + two-level bootstrap 95%) | y starts at 0.2 (caption notes it); F2/F3 gaps are differences between these levels |
| F15_medpool_m1_gate | results/medpool_m1/medpool_m1.md:5-13 (accuracies + Wilson 95%) | Base bar dark, variants blue; legend below the axes per house style; both reference lines labeled in-legend |
| CAPTIONS.md | Written for the stems above (F13 pin numbers + flagged bars substituted from parsed values at build time) | Each caption states n, scorer/interval, and the takeaway |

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

- Single benchmark (GSM8K): tier-3 medpool finetunes blocked (no viable training format; M1 gate failed on all four variants, T10/F15).
- No human review has run: translation-limited subset analysis pending; bjn/bug translators provisional.
- H6 platform independence deferred (0 sft_check cells): all finetuned effects are conditional on the sft/LoRA backend.
- Pooled arm (H3/MathOctopus replication) never bought; -nllb splits never built.
- Primary-base split across phases (see T1 note and GLOSSARY).
- RFT-repair trajectories stay ledger-only (docs/experiments.md 2026-12-06
  approach-A2 row; no results/ artifact): cited from the ledger, not tabulated.
