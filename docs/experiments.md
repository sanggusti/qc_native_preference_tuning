# Experiment registry

Every series, every paid run and every artifact is recorded here. The planner output for a series is pasted in before its first paid run; phases append their numbers and spend as they complete. Amendments to a pre-registered design are logged in section 4, never edited into `docs/methodology.md`.

## 1. Series

| Series | Config | Question | Status | Pre-registration commit |
|---|---|---|---|---|
| S01 | `configs/series/s01_language_medium.yaml` | which language of finetuning data is best for each target language: native, English anchor, Indonesian pivot or pooled (docs/methodology.md) | superseded by S01m for execution (2026-12-05 amendment; managed backend unfundable); design record only | 9bf22cb10bf16f2a61bc87a63c3d939f116519b9 (recorded 2026-12-02, #109; last commit before the first paid probe runs; frozen, see section 4) |
| S01m | `configs/series/s01m_language_medium.yaml` | same as S01, every finetune on the sft backend (Modal LoRA, literature-pinned recipe) | bare-target pilot falsified the data format (en r1 0.10 vs 0.797 base; medpool r1/r2 0.124/0.14 vs 0.576); kept as the (B) evidence series, no further finetunes | 9bf22cb (inherits the S01 freeze; deltas via section 4 only) |
| S01a | `configs/series/s01a_language_medium.yaml` | same as S01m, training question->full-solution from the -solutions sidecars | translated-style SFT harms dose-dependently (en 0.577, id 0.552 vs 0.797 base); kept as evidence, matrix parked (docs/recipe_report.md) | 9bf22cb (inherits the S01 freeze; deltas via section 4 only) |
| S01b | `configs/series/s01b_language_medium.yaml` | same question as S01a; sft trains on RFT native traces (-rft), tier-1 method block crosses the core arms with KTO/DPO-sigmoid/DPO-discopop on -rft-pairs | tier-0 COMPLETE 2026-12-08 (85/85 cells, k=3); pooled rule revises k=3 to k=8 (see S01c); tier-0 stands at achieved precision | dc5875dc43498ae6f13e4b12f2913b119aee8f45 (PR #219 merge; last commit before paid matrix runs; first matrix run follows handover items 2-4) |
| S01c | `configs/series/s01c_language_medium.yaml` | identical to S01b except replicates [1..8] (pooled 10.5 rule: s_r 1.19, max-q 0.275, k=8) | tier-0 k=8 COMPLETE 2026-12-09 (210/210 pooled, verdicts in results/tier0_pooled/); tier-1 buy sequenced 2026-12-09 (sft+KTO+sigmoid first, discopop stays tier-1 unpurchased, en-train cells floor-blocked; cap +$50 to $250 approved), to buy | fba1b9fc0c06554347b2dbf01e853bf5771576fa (PR #232 merge; last commit before paid S01c runs) |
| S02 | to be created from S01 with `max_iterations: 3`, `target_win_rate: 1.0` | does the adaptive AutoScientist loop change the language ranking | planned after S01 tier 0 | |
| S03 | to be created | preference tuning with cross-lingual consistency pairs | planned | |
| S04 | to be created | additional benchmarks and the second language wave (ban, bjn, bug, mad) | planned | |

## 2. S01 plan (from `uv run python -m pipeline.plan`)

| Quantity | Tier 0 | Full series |
|---|---|---|
| Datasets (translated and derived) | 14 | 45 |
| Finetune runs | 15 | 93 |
| Evaluation runs | 85 | 423 |

Per tier (finetunes / evaluations): tier 0, gsm8k on en, id, jv, su, min with the native, English-anchor and Indonesian-pivot arms, 15 / 85; tier 1, the transparent-backend check on en and id (6 runs on Modal) and the contrast base on gsm8k (15), plus base_contrast on tier-0 gsm8k languages (5, amendment #145), 21 / 38; tier 2, Acehnese, Balinese, Banjarese and Buginese in every lower-tier condition and the pooled model, plus base_contrast on tier-2 gsm8k languages (4), 27 / 135; tier 3, the second benchmark (medpool), plus base_contrast on medpool (9), 30 / 165.

Base models (provisional until the Phase 2 floor rule, issue #63): primary `google/gemma-3-4b-it`, contrast `meta-llama/Llama-3.2-3B-Instruct`. Neither id is on the live catalogue of 2026-12-02 (section 8); the floor rule picks from that list. Languages: en, id, jv, su, min (tier 0), ace, ban, bjn, bug (tier 2). Benchmarks: gsm8k (tier 0); medpool (tier 3, decided 2026-11-27). Replicates: 3 (to be confirmed or revised by the Phase 4 rule).

s01_extended (S01 constants plus arc, mmlu, humaneval at tier 3; issue #57): 99 datasets, 183 finetunes, 873 evals; tiers 0-2 unchanged (15/85, 21/33, 27/131).

## 2b. S01m plan (from `uv run python -m pipeline.plan series=s01m_language_medium`)

| Quantity | Tier 0 | Full series |
|---|---|---|
| Datasets (translated and derived) | 14 | 45 |
| Finetune runs | 15 | 87 |
| Evaluation runs | 85 | 417 |

Per tier (finetunes / evaluations): 15/85, 15/32, 27/135, 30/165. Six fewer finetunes and evals than S01: sft_check train jobs coincide with the native en/id jobs and dedup. All 87 finetunes on backend sft. Base models pinned 2026-12-05 (#63): primary Qwen/Qwen3.5-2B, contrast meta-llama/Llama-3.2-3B-Instruct (1B probed and rejected below floor).

## 2c. S01a plan (from `uv run python -m pipeline.plan series=s01a_language_medium`)

| Quantity | Tier 0 | Full series |
|---|---|---|
| Datasets (translated and derived) | 14 | 45 |
| Finetune runs | 15 | 87 |
| Evaluation runs | 85 | 417 |

Identical counts to S01m (same matrix; only the training completion differs). All finetunes train question->full-solution via sft.solutions=true. Base models and floor clearances inherited from the S01m #63 pin.

## 2d. S01b plan (from `uv run python -m pipeline.plan series=s01b_language_medium`)

| Quantity | Tier 0 | Full series |
|---|---|---|
| Datasets (translated and derived) | 14 | 45 |
| Finetune runs | 15 | 168 |
| Evaluation runs | 85 | 642 |

Per tier (finetunes / evaluations): tier 0, gsm8k on en, id, jv, su, min with the native, English-anchor and Indonesian-pivot arms on RFT traces, 15 / 85; tier 1, the sft contrast/check block (15) plus the method block crossing native, English-anchor and regression with KTO, DPO-sigmoid and DPO-discopop (45), 60 / 149; tier 2, ace, ban, bjn, bug in every lower-tier condition including the method variants (36) plus pooled, 63 / 243; tier 3, medpool sft-only (methods stay gsm8k-only), 30 / 165.

Tier-0/1 data status at registration: -rft traces for en, jv, su, min (+id sampling with this series); -rft-pairs for min, jv, su (+en, id sampling with this series); ace/ban/bjn/bug traces and pairs deferred to the tier-2 buy. Coverage floors pinned in series (sft 0.35, pref 0.30) below the observed minima (su traces 0.390, min pairs 0.329). Update 2026-12-07: id-rft complete (807 rows, 0.807, pin d5054fad) so tier-0 data is complete; id-rft-pairs complete (388, 0.388, pin 8452b953); en-rft-pairs complete but BELOW floor (198, 0.198 vs 0.30 pin, sha 0348586e; decision pending, see ledger).

## 2e. S01c plan (from `uv run python -m pipeline.plan series=s01c_language_medium`)

| Quantity | Tier 0 | Tier 1 | Full series |
|---|---|---|---|
| Datasets (translated and derived) | 14 | 5 | 45 |
| Finetune runs | 40 | 160 | 448 |
| Evaluation runs | 210 | 389 | 1637 |

Per tier (finetunes / evaluations): tier 0, 40 / 210; tier 1, 160 / 389 (40 sft contrast/check + 120 method: 40 kto + 40 dpo_sigmoid + 40 dpo_discopop); tier 2, 168 / 628; tier 3, 80 / 410.

Execution (not re-derivation): tier-0 r1-r3 already exist as S01b twins (identical constants and seeds, same row counts) and are not re-run; S01c buys tier-0 r4-r8 (25 finetunes / 125 evals) first per Phase 4, then tier-1 (160 / 389). Tier-1 touches 5 dataset repos, all already in tier-0's 14. Analysis pools S01b r1-r3 + S01c r4-r8 for tier-0 with series membership documented.

Cost warning (measured unit costs: sft ~$0.45, pref ~$1.00, eval ~$0.20): tier-0 r4-r8 ~$36, tier-1 ~$216, total ~$252 against ~$150 remaining of the $200 cap. Full tier-1 at k=8 does not fit the budget as priced; buying needs a scope decision (subset, extra budget, or revisited q) before the first paid S01c run. Pre-registration hash goes in section 1 after this file merges.

## 3. Ledger

One row per phase and per paid unit. Planned numbers come from the planner and the `estimate=True` responses; actuals are filled in when the phase completes.

| Phase | Unit | Planned | Actual | Artifacts and run URLs | Date |
|---|---|---|---|---|---|
| 0 | live model catalogue (`client.autoscientist.list_models()`) with per-size cost | | 17 models listed 2026-12-02 (see below); per-size cost unavailable, no billing endpoint | | 2026-12-02 |
| 0 | fertility, characters per item, bits per byte per language and base | | fertility (primary tpm: en 1.30, id 1.65, jv 2.07, su 2.14, min 2.13, ace 2.38, ban 2.14, bjn 2.04, bug 2.57; id/en ratio 1.27, inside the 1.2-1.6 premise band) and bits/byte (primary: en 1.28, id 1.49, jv 2.66, su 2.83, min 3.23, ace 3.92, ban 3.23, bjn 3.07, bug 3.87; contrast lower on all 9) on FLORES devtest 1012 items | data/covariates/fertility.json, bits_per_byte.json (local) + wandb datagen-covariates runs | 2026-12-02 |
| 0 | NusaX identical-content-token share and chrF++ of each regional language against Indonesian (leakage threshold, D2 covariate) | | 400 pairs/language: identical-token share min 0.28, bjn 0.25, ban 0.20, jv 0.19, su 0.18, ace 0.13, bug 0.07 (en 0.02); chrF++ min 49.4, bjn 44.7, ban 37.2, jv 36.1, su 35.9, ace 30.1, bug 23.8 | data/covariates/similarity.json (local) + wandb datagen-covariates-similarity | 2026-12-02 |
| 0 | register and orthography audit of the FLORES-200 references (jv, min, ace, ban, bjn, bug) | | jv refs: ngoko 459/1012, krama 0 (pin holds); diacritics as pinned (ace o-with-diaeresis/circumflex 1.7% non-ascii; bug e-acute/grave 2.7%; ban e-acute 0.3%; min/bjn quotes only) | data/covariates/reference_audit.json (local) + wandb datagen-covariates run | 2026-12-02 |
| 1 | `language_expansion` probe with `estimate=True` per code | | | | |
| 1 | FLORES-200 devtest calibration per language (Adaption and NLLB-200 chrF++, QE diagnostics) | about 5,000 rows | 8,096 rows Adaption (8/8 verified; NLLB pending) | data/calibration, docs/datasets.md | 2026-11-27 |
| 1 | 50-row gsm8k probe per language with the full quality columns | 250 rows | 50 rows jv, gate green lid 0.92 (amended item rule) | data/translated, data/gate | 2026-11-27 |
| 1 | admitted languages and deferred languages with scores | | | | |
| 2 | 250-item gsm8k test subset translation per admitted language | about 1,250 rows | | | |
| 2 | 250-item base evals per candidate base and language; Belebele id, jv, su probes | | Belebele on gemma-3-4b-it (900 native items each): id 667/900 = .741 [.712,.769], jv 511/900 = .568 [.535,.600], su 485/900 = .539 [.506,.571]; exposure-ordered, all far above chance. 250-item subsets superseded by full base cells (Phase 3 row). | logs/belebele-{id,jv,su}/ | 2026-12-02 |
| 2 | floor rule on id and min, ceiling on en; pinned primary and contrast base with size and cost (issue #63) | | Qwen3.5-4B gsm8k (n=1319): en 1081 .820 [.798,.839], id 901 .683 [.657,.708], min 506 .384 [.358,.410] (locale-primary); Belebele id 759/900 .843, jv 632 .702, su 575 .639. Qwen3.5-2B: en 1051 .797 [.774,.818] (ceiling pass is knife-edge, 4 items under .80, Wilson straddles), id 882 .669 [.643,.694], jv 311 .236 [.214,.259], su 296 .224 [.203,.248], min 363 .275 [.252,.300]; Probe cells report strict match (locale gaps at most 3 items, no verdict change). Belebele 2B collapses on format (bare letters score 0; 161 bare matches on target scored wrong; format-adjusted id still only ~38% vs 4B 84%). Qwen3.5-0.8B: en 726 .550, id 399 .303, jv 124 .094, su 99 .075, min 95 .072 (fails the min floor; 2B is the smallest clearing size by measurement). Llama-3.2-1B: en 628 .476, id 319 .242, min 94 .071 (below floor: rejected with evidence, E7 would die on min). Pinned primary Qwen/Qwen3.5-2B, contrast meta-llama/Llama-3.2-3B-Instruct (already measured min 0.30, E7 viable; en .81 ceiling-bound, disclosed); floor_cleared [en,id,jv,su,min] all measured except en by ceiling-pass. Documented-Indonesian leg: family-level (201-language card claim, verified on the 0.8B/2B/4B READMEs) + Qwen3 lineage (tech report arXiv:2505.09388 language table names Indonesian, Malay, Javanese, Sundanese, Minangkabau, Balinese, Banjar, per docs/research/5_language_as_medium.md:100) + empirical id; Qwen3.5 publishes no per-language list (checked 2026-12-05), and the methodology:138 premise as worded (vendor names regional languages for 0.8B) is unsourced in-repo, flagged here, not relied upon. Tier-3 risk (F4): 2B ANSWER-marker compliance 27% id / 8% jv / 7% su vs 4B id 87% (jv 75%, su 69%) transfers to medpool choice scoring by construction; contingency is a medpool-en format probe before tier-3 spend; gsm8k unaffected (numeric match). Modal A10G $2.05 server-uptime proxy (4B $1.28, 2B $0.24 + jv/su $0.20, 0.8B $0.21, 1B $0.12) | logs/s01m_language_medium/gsm8k/{en,id,min}/base/primary-r0, logs/probe-qwen35-{4b,2b,08b}/, logs/probe-llama32-1b/, wandb eval-gsm8k-{en,id,min}-base-primary-r0 | 2026-12-05 |
| 2 | English-only finetuning probe per second-benchmark candidate; decision recorded as an amendment (issue #62) | | | | |
| 3 | gsm8k test split translation and gate per tier 0 language | 1,319 rows x 4 | 1,319 x 8 incl. tier 2 (partial gate 4/9 rules, bjn/bug provisional); renamed to planner names + en split Nov 30 | sanggusti/gsm8k-{lang}, docs/datasets.md | 2026-11-27 |
| 3 | gsm8k train split translation and gate per tier 0 language | 1,000 rows x 4 | 1,000 x 8 incl. tier 2 (partial gate 4/9 rules, bjn/bug provisional); renamed to planner names + en split Nov 30 | sanggusti/gsm8k-{lang}, docs/datasets.md | 2026-11-27 |
| 3 | derived splits `-rt` (NLLB-200 back-translation), `-pro1`; human-verified subsets | | `-pro1` v2 done 2026-12-05: 9/9 gsm8k test splits, seed 47, 233-239 solved of 1319 per lang (threaded re-execution; 22/22 hand-verified, 60/60 independent re-thread; DiD MDE about 8 points). v1 (777 solved, naive last-expression) invalidated by the sweep collapse and replaced in place (incident 7, issue #178). `-rt` done 2026-12-05: 8/8 back-translations (NLLB-200 3.3B, beams 5, sentence split; 1319 rows each, exact ids, 0 shorts) with rt_chrf fidelity column (floor 30; below-floor: ace 109, bug 37, rest 0-3; Bible-text hallucination in ace). `-nllb` pending eval-split NLLB set; human review not run | sanggusti/gsm8k-{lang}-pro1, sanggusti/gsm8k-{lang}-rt, data/nllb/, data/derived/, docs/datasets.md | 2026-12-05 |
| 3 | full-split base evals on the original and `-pro1` splits (the base and base_pro1 cells) | | 18/18 original-split base cells on gemma-3-4b-it (9 langs x gsm8k 1319 + medpool 250; -pro1 pending at that time). 9/9 base_pro1 cells 2026-12-05 on pro1 v2 (full-split acc: en .826 id .751 jv .496 su .478 min .486 ace .228 ban .325 bjn .486 bug .202; smoke-consistent 9/9): solved-subset drops 34.0 en / 32.8 id / 30.4 jv / 25.3 su / 28.4 min / 13.7 ace / 22.1 ban / 34.5 bjn / 16.0 bug; DiD (en drop minus L drop, BH exploratory) id +1.3 jv +3.0 su +8.4 min +5.9 ban +12.3 bug +18.1 ace +21.0 bjn -0.4, significant only ace (p_BH .002) and bug (p_BH .004): no differential contamination detectable on high-resource languages; ace/bug gaps are floor/noise-confounded (results/pro1/did.md). Two invalid runs discarded first (v1 targets, stale Inspect snapshot; incidents 7-8) derive_split): gsm8k en .89 id .81 jv .56 su .52 min .54 ace .25 ban .37 bjn .55 bug .23; medpool en .50 id .46 jv/min .44 su .38 bjn .39 ban .38 ace .36 bug .36. Floor clears on id [.784,.826] and min [.510,.564]; en ceiling-risk on gsm8k (.89 > .85). Strict vs locale differ on 1 item (ban). Discordance q .16-.68 gives paired MDE 3.1-5.0 at n=1319. Responses mix Indonesian heavily (top-1 GlotLID undercounts Javanese; reported as target/pivot/other). medpool CoT length varies by language (2 vs ~100 words). Cost ~$3 est (one A10G). Contrast (llama-3.2-3B, #145, 18/18 cells): gsm8k en .81 id .63 jv .18 su .21 min .30 ace .15 ban .20 bjn .37 bug .14; medpool en .68 id .44 jv .39 su .45 min .40 ace .38 ban .08(!) bjn .36 bug .21. E7-relevant: contrast levels sit far below primary on regional gsm8k while the ordering roughly holds; ban medpool at 0.076 is systematically below chance. Floor clears on id/min; en ceiling-risk on gsm8k for both bases. Cost ~$3 est. | results/baseline/ + results/baseline-contrast/ (tables, figures, provenance.json); wandb eval-*-base{,_contrast}-{primary,contrast}-r0 + eval-baseline-report; logs/s01_language_medium/*/base*/contrast-r0 | 2026-12-02 |
| 4 | tier 0 gsm8k finetunes (primary base) | 5 languages x 3 replicates = 15 | | | |
| 4 | S01m en pilot r1 (bare-target): loss, artifact, en eval | | loss 0.83, pushed + tokenizer; en eval 5/50 = 0.10 vs 0.797 base (CoT collapse: bare-number completions). Data format falsified for reasoning tasks; no further S01m finetunes | sanggusti/gsm8k-en-s01m_language_medium-qwen35-2b-sft-r1, logs/s01m_language_medium/gsm8k/en/native/primary-r1 | 2026-12-05 |
| 4 | S01m medpool-en r1+r2 (bare-target) + base/r1/r2 evals | | r1 loss 0.81, r2 loss 0.82, both pushed; en evals base 144/250 = 0.576 [.514,.636], r1 31/250 = 0.124, r2 35/250 = 0.14. Criterion-1 (>=0.626) FAILED seed-robustly; mechanism is format collapse (free-text prose, train never showed the choices block). (B) dead on both task types | sanggusti/medpool-en-s01m_language_medium-qwen35-2b-sft-r{1,2}, logs/s01m_language_medium/medpool/en/ | 2026-12-06 |
| 3 | gsm8k train solution sidecars id/jv/su/min (approach A datagen) | 4x1000 rows | 4x1000/1000 pushed, all mechanically verified (target + annotation math + prose digits); 27 hand fixes incl. 2 real mistranslations caught (min 03976 cardinal->ordinal, min 05111 ten->limo words); 1 source erratum preserved deliberately (06094 subtracting-8); Modal LLM gemma-4-12B-it, ~$4 est | sanggusti/gsm8k-{id,jv,su,min}-solutions (+en source sidecar), data/translated/ | 2026-12-06 |
| 4 | S01a solution pilots en/id r1 + dose probes (approach A result) | | en r1 full-test 0.577, id r1 0.552 (en-anchor 0.663) vs 0.797 base: full-solution SFT also degrades; harm is dose-dependent (1-epoch 0.682, lr 5e-5 0.626). Matrix parked; see docs/recipe_report.md + results/recipe/ | sanggusti/gsm8k-{en,id}-s01a_language_medium-qwen35-2b-sft-r1, sanggusti/dev-* probes | 2026-12-06 |
| 4 | RFT solution mining en/min/jv/su (approach A2 datagen) | 4x1000 rows | en 914 (0.914), min 427 (0.427), jv 395 (0.395), su 390 (0.390) kept; 89-162 looped traces per lang recorded as misses, never fatal. Coverage gap is a base-ability finding: the 2B solves ~40% in-language vs 91% en. A10G ~$2.75 | sanggusti/gsm8k-{en,min,jv,su}-rft, data/rft/ | 2026-12-06 |
| 4 | RFT pilots en/min r1 + evals (approach A2 result) | | en-RFT (914 traces) -> en 0.798 vs 0.797 base: native-style SFT is neutral, no harm (style-conflict mechanism confirmed; translated-style 0.577 harmed). min-RFT (427 traces) -> min 0.362 vs 0.275 base (+8.7), en anchor 0.763 vs 0.797 (-3.4 specialization tradeoff). jv-RFT (395) -> jv 0.300 vs 0.236 (+6.4), en 0.766 (-3.1). su-RFT (390) -> su 0.250 vs 0.224 (+2.6), en 0.758 (-3.9). Pattern: low-resource RFT gains +2.6 to +8.7 native at ~3-4 points en cost. A100 SFT ~$1.00, A10G evals ~$0.40 est | sanggusti/dev-gsm8k-{en,min,jv,su}-rft-s01a-qwen35-2b-sft-r1, logs/dev-rft-*/ | 2026-12-06 |
| 4 | RFT pairs mining min/jv/su (approach C datagen) | 3x1000 rows | min 329 (0.329), jv 325 (0.325), su 345 (0.345) pairs kept with temp instrumentation; A10G ~$2.00 | sanggusti/gsm8k-{min,jv,su}-rft-pairs, data/rft/ | 2026-12-06 |
| 4 | preference ladder pilots on min (approach C result) | | 5e-7 recipe (Zephyr full-model LR): all flat — KTO 0.280, discopop 0.282, sigmoid 0.282 native (base 0.275); sigmoid loss stuck at ln2 (no learning). 3 epochs same flat (dose ruled out). At 5e-6 (10x, LoRA-appropriate): KTO 0.331 (+5.6, en 0.769/-2.8), sigmoid 0.318 (+4.3, en 0.799/+0.2 no cost), discopop 0.276 (+0.1, en 0.776/-2.1; loss moves, accuracy doesn't). Ranking: RFT-SFT 0.362 > KTO 0.331 > sigmoid 0.318 >> discopop 0.276 ~= base. A100 SFT ~$3.50, A10G evals ~$1.00 est | sanggusti/dev-gsm8k-min-*-pref-r1, logs/dev-pref-*/ | 2026-12-06 |
| 4 | preference ladder jv/su at working LR (approach C result) | | jv (base 0.236/0.797): KTO 0.277 (+4.1, en 0.783/-1.4), sigmoid 0.265 (+2.9, en 0.803/+0.6), discopop 0.224 (-1.2, en 0.782/-1.5); RFT-SFT 0.300 (+6.4, en 0.766/-3.1). su (base 0.224/0.797): KTO 0.322 (+9.8, en 0.799/+0.2), sigmoid 0.309 (+8.5, en 0.809/+1.2), discopop 0.234 (+1.0, en 0.790/-0.7); RFT-SFT 0.250 (+2.6, en 0.758/-3.9). Consistent ranking KTO > sigmoid >> discopop~=base on all 3 langs; on su preference beats RFT-SFT outright with no en cost. Sigmoid never costs en (small gains); discopop loss moves but accuracy doesn't (harms jv). | sanggusti/dev-gsm8k-{jv,su}-*-pref-r1, logs/dev-pref-*/ | 2026-12-06 |
| 4 | RFT traces id (S01b tier-0 gap datagen) | 1000 rows | 807 (0.807) pushed, version stamp rft/Qwen/Qwen3.5-2B-k3-fba94b35 matches en/min/jv/su; pin recorded; floor 0.35 cleared. Caveat: two sampling sessions with resume, rows uncovered in session 1 got a second round, so coverage is not strictly single-pass comparable. A10G $0.52 | sanggusti/gsm8k-id-rft, data/rft/ | 2026-12-07 |
| 4 | RFT pairs id (S01b tier-1 gap datagen) | 1000 rows | 388 (0.388) pushed, stamp rft-pairs/Qwen/Qwen3.5-2B-k3-fba94b35; floor 0.30 cleared; pin recorded. Temp confound as designed (chosen 268 at temp 0.0, rejected 168 at 1.0; both temps stored per row). A10G $0.63 | sanggusti/gsm8k-id-rft-pairs, data/rft/ | 2026-12-07 |
| 4 | RFT pairs en (S01b tier-1 gap datagen) | 1000 rows | 198 (0.198) pushed, stamp rft-pairs/Qwen/Qwen3.5-2B-k3-fba94b35; BELOW the 0.30 floor: the base solves ~91% in English so most rows yield no wrong trace (mechanism confirmed, not a bug). Tier-1 en method cells (native_kto, english_anchor_*, regression from en) cannot train at pin; decision pending (dev pilot on 198 vs hotter re-mine vs park). A10G ~$0.60 | sanggusti/gsm8k-en-rft-pairs, data/rft/ | 2026-12-07 |
| 4 | en KTO viability pilot on 198 pairs (deviation) | | kto loss 0.476, pushed; en eval 0.7491 vs 0.7908 base (-4.2): NOT viable, harms at this dose on the base's strongest language (min/jv/su KTO helped at 329-345 pairs). en method cells stay deviation-only; re-mine vs park decision with user. A100 $0.99 | sanggusti/dev-gsm8k-en-kto-pref-r1, logs/dev-kto-en/ | 2026-12-08 |
| 4 | S01b en native r1 (first matrix finetune) + vertical slice evals | | loss 0.236 on 914 rows, pushed; native/en 0.8052 [.7829,.8256], native_pro1 0.7498, base 0.7908, base_pro1 0.7460 (all n=1319); native effect +1.44 (95% CI -1.59 to 4.55, McNemar p 0.20, inside the 3pt band); pro1 DiD +1.06 (CI -3.49 to 5.61, bootstrap p 0.65, both arms drop ~5pts so it is re-instantiation difficulty, not contamination). A100 $0.50 + A10G server time | sanggusti/gsm8k-en-s01b_language_medium-qwen35-2b-sft-r1, results/vertical_slice/, logs/s01b_language_medium/gsm8k/en/, wandb eval-gsm8k-en-*-primary-r1/r0 | 2026-12-07 |
| 4 | run_cells first live run + slice fixes (spec pre-registered before evals) | | 4/4 cells smoke-passed first try; 2 server cycles with exact /v1/models identity. Fixes the slice exposed: filter.replicate (single-replicate sweeps), lid_model_path wiring (per-response GlotLID labels in exports; en outputs 57% eng_Latn, 43% math-symbol unclassifiable), cycle_server wrapper (stop/redeploy/poll/endpoints), slice_report driver (cells + contrasts + forest + provenance, no hand numbers). Slice ran with these uncommitted (provenance commit 2bfbea8); PR follows | results/vertical_slice/spec.md, pipeline/evals/cycle_server.py, pipeline/evals/slice_report.py | 2026-12-07 |
| 4 | GRPO-lite min pilot stage 1: 100 train rows -> 34 prompts, 17 steps (deviation) | | grpo loss 0.15, pushed; min eval 0.2585 vs 0.275 base (-1.7, noise), en 0.7938 vs 0.7908 (flat): loop proven (rollout/update/push/serve/eval) but 17 steps move nothing. Step time 2.8min => full 329 (165 steps) exceeds the 7200s timeout; stage 2 is max_rows=500 (~165 prompts, ~83 steps, ~4h). Two fast failures first (vLLM sync hierarchy, batch-32 OOM), $0.29. A100 $1.57 | sanggusti/dev-gsm8k-min-grpo-100-r1, logs/dev-grpo-min*/ | 2026-12-08 |
| 4 | GRPO-lite min pilot stage 2: max_rows=500, TIMEOUT, no artifact | | 7200s timeout hit mid-training (my dose math was wrong: ~83 steps x 166s/step needs ~3.8h + startup, not 2h); save_strategy=no so nothing salvaged. A100 $4.00. Retry needs a decorator timeout bump (18000s) + PR; or park GRPO-lite with evidence. Decision with user | - | 2026-12-08 |
| 4 | s_r probe: en native x 3 replicates | | r1 0.8052, r2 0.7938, r3 0.7862 (losses 0.2361-0.2362, near-identical); s_r 0.95pts, df=2, 95% CI [0.50, 6.00]; pairwise McNemar p 0.08-0.51 (mutually consistent); measured q 0.141 beats the 0.20 plan value. Probe supports k=3 as the initial tier-0 depth (MDE 3.62 at k=3 vs 5pt target); the registered pooled rule (df=10) governs and confirms or revises k once tier-0 lands (strict interval rule uninformative at df=2: upper 6.00). Watch: monotone r1>r2>r3 decline across seeds 11/22/33, n=3 too small to call. A100 2x$0.45 + A10G server time | sanggusti/gsm8k-en-s01b_language_medium-qwen35-2b-sft-r{1,2,3}, logs/s01b_language_medium/gsm8k/en/native/primary-r{1,2,3} | 2026-12-07 |
| 4 | tier-0 fan-out finetunes id/jv/su/min x r1/r2/r3 (12 runs) | 12 | 12/12 pushed, replicate-stable losses (id 0.357, jv 0.693, su 0.656, min 0.546; within-lang spread < 0.003); rows match coverage (807/395/390/427). A100 $3.44 | sanggusti/gsm8k-{id,jv,su,min}-s01b_language_medium-qwen35-2b-sft-r{1,2,3} | 2026-12-08 |
| 4 | tier-0 eval fan-out incident: regression log-dir collision | 79 cells | sweep exited 0 but only 76 markers: the four train languages' regression cells shared one log dir per replicate, so jv/su/min skipped on id's completed marker. Fix: regression-family dirs carry -train (other paths untouched, markers keep working); id's 3 valid dirs moved bit-preserving to regression-id/; 9 cells re-run. No data lost | logs/s01b_language_medium/gsm8k/en/regression-{id,jv,su,min}/ | 2026-12-08 |
| 4 | tier-0 eval fan-out: 85/85 cells (15 checkpoints + base) | 85 | 85/85 smoke-passed; one incident (regression log-dir collision, 9 cells re-run, no data lost). Pooled native: en 0.795, id 0.681, jv 0.289, su 0.272, min 0.372. A10G ~$8 est (server-uptime proxy: ~11h wall at 10 cells/hr + recovery + GRPO evals) | logs/s01b_language_medium/gsm8k/*, wandb eval-gsm8k-*-primary-r* | 2026-12-08 |
| 4 | GRPO-lite min pilot stage 2: 165 prompts, 83 steps (deviation) | | grpo loss 0.115, pushed; min eval 0.2866 vs 0.275 base (+1.2, noise), en 0.7892 vs 0.7908 (flat): NO learning signal at 83 steps while offline methods gain 4-9pts at the same scale. PARKED with evidence: both vLLM modes structurally blocked, HF rollouts too slow for dose (full 329 = 7.6h), survey floor needs thousands of prompts (have 329). A100 $7.61 | sanggusti/dev-gsm8k-min-grpo-500-r1, logs/dev-grpo-min500*/ | 2026-12-08 |
| 4 | tier-0 primary family (Delta anchor/pivot minus native, Holm, TOST 3pt) | 7 contrasts | id Delta_en +1.67 undetermined; jv Delta_en -0.23 equivalent; su Delta_en +0.05 equivalent; min Delta_en -7.03 DIFFERENT (native beats anchor; pre-registered H2-against outcome); jv Delta_id +0.61 equivalent; su Delta_id +2.86 nominally different unadjusted (p_holm 0.20); min Delta_id -7.68 different. min is the standout: native wins ~7pts over both. | results/tier0/ | 2026-12-08 |
| 4 | replicate rule from the pooled s_r; extra replicates if required | | pooled native cells: s_r 1.19, df=10, CI [0.83, 2.09], max-q 0.275 => k=8 (interval straddles bands, larger k chosen; NOT paused). REVISES the probe's k=3: tier-1+ needs 8 replicates per cell for the 5pt target (new series file per changing-constants rule); tier-0 stays k=3 reported at achieved precision. Decision with user | results/tier0/, src/analysis/inference.py | 2026-12-08 |
| 4 | S01c tier-0 r4-r8 finetunes (25 sft) | 25 | 25/25 pushed, replicate-stable losses matching the S01b twins (en 0.236, id 0.357, jv 0.693, su 0.657, min 0.547; within-lang spread < 0.007); rows match coverage (914/807/395/390/427). A100 $8.08 | sanggusti/gsm8k-{en,id,jv,su,min}-s01c_language_medium-qwen35-2b-sft-r{4..8} | 2026-12-09 |
| 4 | S01c tier-0 r4-r8 evals (125 cells) | 125 | 125/125 exports (124 sweep done + en native r4 from the pre-sweep smoke, skipped on its completed marker, export present), 0 failed, 25/25 server cycles, no incidents; en native r5 0.8271 above the r1-r4 range (replicate spread, in the pooled variance). A10G ~$8 est (server-uptime proxy, ~11.8h wall) | logs/s01c_language_medium/gsm8k/*, wandb eval-gsm8k-*-primary-r{4..8} | 2026-12-09 |
| 4 | pooled tier-0 k=8 primary family (S01b r0-r3 twins + S01c r4-r8, 210/210) | 7 contrasts | id Delta_en +0.85 EQUIVALENT (was undetermined at k=3); jv/su Delta_en equivalent; min Delta_en -6.58 different; jv Delta_id equivalent; su Delta_id +2.63 DIFFERENT (p_holm 0.021, pivot beats native); min Delta_id -6.35 different. Twin loader (--twin-series/--twin-replicates) + shared-key provenance fix. Invocation: tier_report --series s01c_language_medium --twin-series s01b_language_medium --twin-replicates 0,1,2,3 --output-dir results/tier0_pooled | results/tier0_pooled/, pipeline/evals/tier_report.py | 2026-12-09 |
| 4 | S01c tier-1 scope decision | | user approved 2026-12-09: buy sft contrast/check + KTO + sigmoid first (~$118 est: 104 finetunes + 205 evals); discopop cells stay tier-1 unpurchased (buy sequencing, no design change, purchasable later); en-train method cells blocked by the below-floor rule (0.198 + harmful pilot); cap 200 -> 250 | docs/experiments.md §1 S01c row, configs/modal_rates.yaml | 2026-12-09 |
| 4 | achieved precision at k=8 (rule applied once, k=8 stands) | | pooled s_r 1.109, df=35, CI [0.90, 1.45], max-q 0.275: recomputation gives k=4, i.e. achieved MDE beats the 5pt target. Per 10.5 (s_r estimated once) k=8 stands for tier-1+; no downgrade series | results/tier0_pooled/ | 2026-12-09 |
| 4 | tier 0 gsm8k evals (native, english_anchor, indonesian_anchor, regression, round_trip, native_pro1) | | | | |
| 5 | sft_check runs on Modal (en, id) and their evals; H6 verdict (issue #61) | 2 x 3 | | | |
| 5 | tier 1 contrast-base finetunes and evals | 5 x 3 | | | |
| 6 | Acehnese translation, gate, finetunes and evals if admitted and above floor | test 1,319, train 1,000; 3 + 3 finetunes | | | |
| 6 | pooled finetunes and evals on gsm8k | 1 x 3 | | | |
| 7 | second benchmark: translation, finetunes, evals | | medpool 1000+250 x 8 translated, partial gate (finetunes/evals pending); renamed to planner names + en split Nov 30 | sanggusti/medpool-{lang}, docs/datasets.md | 2026-11-28 |

## 4. Amendments

| Date | Series | Change | Reason | Commit |
|---|---|---|---|---|
| 2026-11-22 | s01_language_medium | Admit ban, bjn, bug at tier 2 (S01 grows six to nine languages; full matrix now 45 datasets, 93 finetunes, 405 evals) | maintainer decision: wider low-resource coverage behind the same gate and floor rule | |
| 2026-11-22 | s01_language_medium | Pin sampling_seed 47 for the fixed train subset (was unspecified) | methodology 5.1 requires a fixed seeded subset; first pin, not a change | |
| 2026-11-23 | s01_language_medium | Pin gate judge to google/gemma-4-12B-it on Modal L40S (was unspecified) | current multilingual coverage at a servable size; endpoint URL recorded per run | |
| 2026-11-23 | s01_language_medium | Translate one column per Adaption run, join by id, clear expansion explicitly | live smoke showed prompt-column-only output, unstable download order, and probe config inheritance | |
| 2026-11-26 | s01_language_medium | LID verdict whole-item (was per-sentence); bjn/bug admitted provisionally (lid 0.67/0.43; refs 0.76/0.84, bug translator emits Indonesian) | sentence GlotLID cannot separate jv/ind; tier-2 provisional path invoked | |
| 2026-11-27 | s01_language_medium | Second benchmark is medpool (500+500 train, 125+125 test medqa+medmcqa pool); candidate evaluation skipped | maintainer decision on #62: pooled coverage within ~250cr budget; letter-answer and near-chance risks noted, not probed | |
| 2026-11-28 | s01_language_medium | medpool LID verdicts compare against per-language truncated-reference bars (share of the 1012 FLORES devtest refs, truncated to the first 5 words, labelled target at or above the step-0 calibrated threshold): id 0.78, jv 0.57, su 0.58, min 0.55, ace 0.65, ban 0.48, bjn 0.42, bug 0.53 (exact counts in docs/datasets.md incident 6; recorded 2026-12-02, #109; was the frozen 0.90 bar, which gsm8k keeps) | 0.90 bar calibrated on full sentences fails fragmentary medpool items and even truncated human refs; every medpool translation verifies above its bar except bug (0.20, stays provisional) | |
| 2026-12-02 | s01_extended | Second benchmark synced medqa to medpool (tier 3), mirroring the S01 Nov 27 decision; arc, mmlu, humaneval unchanged | #110: the 99/183/873 counts now describe the same series as S01; alignment only, no new constant | |
| 2026-12-02 | s01_language_medium, s01_extended | Pooled train set excludes provisional languages below the admission bar (`pool_exclude: [bjn, bug]` in both series files); either rejoins when its quality rules pass, and an explicit `languages=` override still builds the with-provisional set for the with/without comparison | issue #105: bug translator emits Indonesian (gsm8k lid 0.43), bjn at 0.67 vs the 0.90 bar, and the step-5 provisional clause covers reviewer unavailability, not failed translation; without the rule Indonesian-labeled-as-bug rows would enter E3 | |
| 2026-12-02 | s01_language_medium | Medpool power row: n=250 test, paired MDE 6.9/7.9/9.7 points at q=0.15/0.20/0.30 (methodology 10.5 formula); the n=1,273 MedQA row applies to no S01 cell; the 3-point equivalence verdict is not estimable at n=250 (item SE alone 2.8 points); tier-3 medpool contrasts are descriptive/exploratory with no equivalence verdict | #103: medpool replaced medqa with a 250-item test, so the equivalence bound is unreachable there | |
| 2026-12-02 | s01_language_medium | English-only finetuning probe (docs/benchmarks.md section 4 criterion 1) must pass before any tier-3 medpool finetune; the outcome is recorded as an amendment; criteria 3 (above chance on id/min), 5 (reasoning trace) and criterion-4 culture-bound tagging of medmcqa stems stay open | #103: the 2026-11-27 amendment skipped the section-4 probe, so tier-3 finetunes are blocked until the probe outcome lands | |
| 2026-12-02 | s01_language_medium | Pre-registration recorded late as 9bf22cb (last commit before the first paid probe runs); methodology frozen, future changes via amendments only (#109) | hash unrecorded through the Nov 27-28 paid runs; #89 edited the LID rule in place after paid probes began (covered by the Nov 26 row, spirit met, letter restored by this freeze); later series edits are the medpool switch (Nov 27 row) and the floor_cleared enforcement key (Nov 30, empty default, no constant changed); pool_exclude carries its own row (#105 row) | |
| 2026-12-02 | s01_language_medium | Primary family (10.3) is 15 contrasts with all nine languages admitted (eight Delta_en plus seven Delta_id); tier-0 seven stands, tier-2 eight (ace, ban, bjn, bug crossed with the en and id contrasts); provisional languages count as admitted for family size and are flagged; exploratory pairwise count is 10 at tier 0 and 36 with all nine (#109; the 'nine once ace is admitted' and '15 pairwise' parentheticals are stale since ban, bjn, bug joined) | ban, bjn, bug admission (Nov 22) grew the family without updating the count; Holm runs over 15 per benchmark | |
| 2026-12-02 | s01_language_medium | 10.5 replicate formula takes s_r as a fraction (points divided by 100); the s_r bands (1.5, 2.0, 2.5) stay in points as written and the k values are unchanged; code already converts (src/analysis/inference.py replicate_k_needed, mde_with_replicates) (#109) | formula mixes units as written (s_r in points breaks it); clarification only, not a design change | |
| 2026-12-02 | s01_language_medium | New tier-1 eval-only condition base_contrast (train null, bases [contrast], both benchmarks): 18 evals, 0 finetunes, 0 datasets; series totals now 45 / 93 / 423 with tiers 15/85, 21/38, 27/135, 30/165 | #145: E7 needs a contrast-base baseline and #63 needs contrast floor evidence; no new constants, decoding and analysis unchanged | |
| 2026-12-05 | s01_language_medium | Hyperparameter pin enforced with pre-registered train_on_inputs=true (and training_type=lora) over the live recommend_hyperparams fields, which return train_on_inputs=false; enforcement at pin time, submit-time assertion against drift | #171: verbatim pinning would run completion-only loss and null the gsm8k treatment (completion is a bare number); no constant changed, only the endpoint surprise resolved; formal pin still waits for the #63 base choice | |
| 2026-12-05 | s01m_language_medium (new series) | S01 executes on Modal: every finetune condition uses backend sft (Modal LoRA); sft.hyperparams pinned from a literature recipe (lr 2e-4, r 16, alpha 32, cosine, 3 epochs on 1000 rows) instead of an AutoScientist recommendation; H6 (platform independence) deferred, sft_check coincides with native en/id | #182/#184: ~100 Adaption credits cannot fund the managed loop; new series file per the changing-constants rule, S01 file untouched; base choice still pending #63 (any HF id now allowed). Incidental: S01m block style repairs S01's flow-mapping description bug on native/english_anchor (planner-unread field; S01 frozen as is) | |
| 2026-12-05 | s01m_language_medium | Phase 2 base pin (deferred decision, not a constant change): primary Qwen/Qwen3.5-2B, contrast meta-llama/Llama-3.2-3B-Instruct, slugs qwen35-2b/llama32-3b, floor_cleared [en,id,jv,su,min] | #63 probes (n=1319, Wilson in ledger): 0.8B fails min floor (.072), 2B clears every leg (en .797 knife-edge under .80, id .669, jv .236, su .224, min .275), 4B trips the ceiling (.820); 2B is the smallest clearing size by measurement across three sizes. Llama-1B probed and rejected (min .071 below floor, E7 would die); 3B adopted on its measured min .30 with en ceiling-bound disclosed. Belebele-2B collapse is a choice-scorer format artifact (marker compliance 27%/8%/7% vs 4B 87%/75%/69%), recorded with a medpool-en format probe as the tier-3 contingency | |
| 2026-12-06 | s01m_language_medium | Bare-target SFT falsified on both task types; medpool criterion-1 FAILED (base .576, r1 .124, r2 .140; bar .626); no further S01m finetunes; tier-3 medpool finetunes have no viable training format in this design until resolved | #182 pilots: gsm8k-en r1 0.10 vs 0.797 (CoT collapse), medpool-en r1/r2 far below chance (format collapse: train never showed the choices block). The pre-registered prompt->target format cannot carry any S01 effect | |
| 2026-12-06 | s01a_language_medium (new series) | S01m matrix with sft.solutions=true: question->full-solution training from -solutions sidecars; S01m kept as the (B) evidence series | #182 approach (A): data-format change per the changing-constants rule; bases, floors, hyperparams inherited measured, not re-decided | |
| | | | | |

## 5. Artifacts

Datasets `sanggusti/{benchmark}-{language}` (splits train, test), derived splits `-rt`, `-nllb`, `-pro1`, pooled sets `-all`; models `sanggusti/{benchmark}-{train_language}-{series}-{base}-r{replicate}`; wandb project `qc_native_preference_tuning`. Fill in URLs as they are produced.

| Artifact | URL | Gate or run summary |
|---|---|---|
| | | |

## 6. Roadmap of stage modules

Tracked as follow-up issues; the planner prints these entry points. All modules are implemented with tests (204 pass, 2026-12-02); what remains is running them in phase order.

| Module | Needed by | Status |
|---|---|---|
| `pipeline/covariates/fertility.py`, `bits_per_byte.py` (+ `similarity.py`, `reference_audit.py`) | Phase 0 | implemented (#49; `tests/test_covariates.py`), not yet run |
| `pipeline/datagenerator/translate_benchmark.py` | Phase 1 | implemented (#50; `tests/test_translate_benchmark.py`); ran for gsm8k, medpool, FLORES calibration (see `docs/datasets.md`) |
| `pipeline/datagenerator/gate.py` | Phase 1 | implemented (#51; `tests/test_gate.py`); ran partial gate 4/9 rules (see `docs/datasets.md`) |
| `pipeline/datagenerator/calibrate_flores.py` | Phase 1 | implemented (`tests/test_calibrate_flores.py`); ran 8,096 rows |
| `pipeline/datagenerator/review_export.py`, `review_import.py` | Phase 1 | implemented (#58; `tests/test_review_kit.py`), review not yet run |
| `pipeline/modal_runner/nllb_translate.py` | Phase 1 | implemented (#52; `tests/test_nllb.py`), NLLB set not yet run |
| `pipeline/modal_runner/budget.py` | Phase 1 | implemented (`tests/test_modal_budget.py`) |
| `pipeline/evals/serve_modal.py`, `pipeline/evals/run_cells.py` | Phase 2 | implemented (#55; `tests/test_eval_sweep.py`), sweeps not yet run |
| `pipeline/datagenerator/derive_split.py` | Phase 3 | implemented (#53; `tests/test_derive_split.py`), `-rt`/`-pro1` splits not yet run |
| `pipeline/training/autoscientist_finetune.py` | Phase 4 | implemented (#54; `tests/test_autoscientist_finetune.py`), finetunes not yet run (blocked: zero Adaption credits, hyperparams unpinned) |
| `pipeline/training/sft_finetune.py` | Phase 5 | implemented (#61; `tests/test_sft_finetune.py`), not yet run (blocked: same recipe decision, see `docs/modal_cost_model.md`) |
| `pipeline/datagenerator/pool_benchmark.py` | Phase 6 | implemented (#53; `tests/test_medpool.py`), pooled set not yet built (pool_exclude rule, #105) |
| `src/analysis/` | Phase 4 | implemented (#56; equivalence test #64; `tests/test_analysis.py`, `tests/test_equivalence.py`), no eval logs to analyze yet |
| `src/evals/tasks/translated_benchmark.py` | Phase 2 | implemented incl. code_exec sandbox scoring and arc/mmlu/humaneval layouts (#57) |
| `pipeline/preflight.py` | Phase 4 | implemented (`tests/test_preflight.py`); tier/floor/name gate enforced by both training entry points |

Decisions: the second benchmark is medpool (#62, decided 2026-11-27, see section 4); the base model size against the floor rule is pending (#63, Phase 2). Execution of Phases 0 to 2 is #59 (open); the human review kit is done (#58).

## 7. Pre-flight record for the first paid run

Before the first `datasets.run` or `autoscientist.create` of S01, this section is filled with the items of the AGENTS.md checklist: the config path, the dataset verification, the model verification from the live catalogue, the push targets, the wandb run names, the cost from `estimate=True`, and the smoke run that preceded it.

## 8. Live model catalogue (Phase 0, 2026-12-02)

From `client.autoscientist.list_models()` (Adaption SDK 0.10.0). The methodology (4.1) names this list authoritative for base-model selection.

| Model id | Methods | Training types |
|---|---|---|
| google/gemma-3-4b-pt | sft | lora, full |
| google/gemma-4-31B-it | sft, dpo | lora, full |
| google/gemma-4-31B-it-VLM | sft, dpo | lora |
| openai/gpt-oss-120b | sft, dpo | lora |
| openai/gpt-oss-20b | sft, dpo | lora |
| meta-llama/Llama-3.3-70B-Instruct-Reference | sft, dpo | lora, full |
| meta-llama/Llama-4-Scout-17B-16E-Instruct | sft, dpo | lora |
| mistralai/Mixtral-8x7B-Instruct-v0.1 | sft, dpo | lora, full |
| nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16 | sft, dpo | lora |
| nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16 | sft, dpo | lora |
| Qwen/Qwen3-4B-Base | sft, dpo | lora, full |
| Qwen/Qwen3.5-122B-A10B | sft, dpo | lora |
| Qwen/Qwen3.5-2B | sft, dpo | lora, full |
| Qwen/Qwen3.5-4B | sft, dpo | lora, full |
| Qwen/Qwen3.5-9B | sft, dpo | lora |
| Qwen/Qwen3.6-27B | sft, dpo | lora, full |
| Qwen/Qwen3.6-35B-A3B | sft, dpo | lora |

Finding: neither provisional S01 base id is on the list. `google/gemma-3-4b-it` is absent (only the `-pt` pretraining checkpoint at 4B); `meta-llama/Llama-3.2-3B-Instruct` is absent (no Llama 3.2 at all). The Phase 2 floor rule (issue #63) must therefore pick from this catalogue, and the series `base_models` will move by amendment when it does. No design text changes until then.
