# Figure captions

## F1_as_run_design

As-run design. Baseline and recipe pilots feed the main native-vs-anchor family (8 replicates), the method block, the second-base exposure check, and the contamination check. The pooled arm, second-benchmark finetunes, and second-opinion splits were not run.

## F2_primary_family_tier0

Primary family, pooled main run (Qwen 3.5 2B, GSM8K, n = 10552/cell). Points are tuned accuracy differences in points with two-level bootstrap 95% intervals; the grey band is the 3-point equivalence region. Negative favors native tuning. Indonesian, Javanese, and Sundanese are equivalent to English tuning; Minangkabau favors native tuning. Shared-cell intervals come from this panel's own bootstrap run (see T2 note).

## F3_primary_family_tier2

Extension adding Banjarese (*) under one Holm-9 family. Banjarese rides a provisional translator, hence the flag; its rows join the Minangkabau pattern (native wins). The Sundanese pivot row stays significant: Indonesian-pivot tuning beats native tuning there. Shared-cell intervals come from this panel's own bootstrap run (see T3 note).

## F4a_method_efficacy

Preference-method efficacy vs the RFT-SFT reference (exploratory BH; filled markers are BH-significant at 5%; Qwen 3.5 2B, GSM8K, n = 10552/cell). Upper panel: four core languages under one 24-contrast family (12 efficacy + 12 English-cost); lower panel: Banjarese under a separate 4-contrast family. Only KTO on Sundanese beats the reference; DiscoPop harms all four core languages.

## F4b_english_cost

English-side cost of preference methods (open markers: all BH-null; same panels, families, and design cells as F4a). No method shows a detectable change on English eval.

## F5_exposure_gsm8k

Untuned accuracy against bits per byte on FLORES devtest (Gemma 3 4B, GSM8K, n = 1319). Point size is fertility in tokens per word under the Gemma 3 4B tokenizer; color is translator chrF on FLORES (English, the source language, is the grey star). Lower bits-per-byte tracks higher accuracy (Spearman -0.93, docs/baseline_report.md); the Javanese/Sundanese/Minangkabau cluster breaks strict monotonicity. Banjarese rides a provisional translator (chrF 45.4, results/baseline/flores_quality.md).

## F6_baseline_levels

Untuned GSM8K accuracy per language and base with Wilson 95% intervals (n = 1319). Dotted and dashed lines mark the floor (0.15, the Minangkabau rule; the Indonesian 0.30 rule is not drawn) and ceiling (0.80) gates; English trips the ceiling on both bases.

## F7_discordance_gsm8k

Pair discordance: share of GSM8K items (n = 1319) where two languages disagree under untuned Gemma 3 4B. Higher discordance widens paired intervals and the minimum detectable effect.

## F8_contamination_did

Contamination diff-in-diff per language (untuned Gemma 3 4B, n ~ 240 solved pairs, two-level bootstrap 95% intervals unadjusted for multiplicity; inference by BH over 8 pairs). Near-zero rows (Indonesian, Javanese, Banjarese) mean the fresh-number drop is shared digit fragility, not English-specific memorization. Filled markers are BH-significant but floor/noise-confounded.

## F9_pro1_pipeline

Fresh-number pipeline per language (English counts shown; solved total ranges 233-239 across all nine languages including English). Items fail the question screen, the digit-parallel check, or the chain check before joining the solved set used in F8/T6.

## F10_recipe_dose_response

Full-solution SFT degrades GSM8K English at every tested dose (Qwen 3.5 2B, LoRA r16, 1000 rows; bootstrap 95%). Dashed line: untuned base. More training is worse on each knob.

## F11_recipe_flips

Paired flips for recipe pilots: items the base got right that tuning broke vs items tuning fixed (group n under labels: GSM8K n = 1319, medpool n = 250, so bar heights are not cross-comparable; the n = 50 answer-only pilot arm is in T7, not here). All rows run against tuning (McNemar p < 1e-14).


SOURCES: captions describe the paper/figures PNG/PDF pair of the same stem; each figure's data source is listed in paper/MANIFEST.md.
