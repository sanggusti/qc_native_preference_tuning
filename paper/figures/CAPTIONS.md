# Figure captions

## F1_as_run_design

As-run design. Baseline and recipe pilots feed the main native-vs-anchor family (8 replicates), the method block, the second-base exposure check, and the contamination check. The pooled arm, second-benchmark finetunes, and second-opinion splits were not run.

## F2_primary_family_tier0

Primary family, pooled main run (Qwen 3.5 2B, GSM8K, n = 10552/cell). Points are tuned accuracy differences in points with two-level bootstrap 95% intervals; the grey band is the 3-point equivalence region. Negative favors native tuning. Filled markers are Holm-different rows; open markers are null (equivalence reads off the band). Indonesian, Javanese, and Sundanese are equivalent to English tuning; Minangkabau favors native tuning. Shared-cell intervals come from this panel's own bootstrap run (see T2 note).

## F3_primary_family_tier2

Extension adding Banjarese (*) and Balinese under one Holm-11 family. Banjarese rides a provisional translator, hence the flag; both languages' rows join the Minangkabau pattern (native wins). The Sundanese pivot row stays significant: Indonesian-pivot tuning beats native tuning there. Marker fill follows F2. Shared-cell intervals come from this panel's own bootstrap run (see T3 note).

## F4_methods

Preference methods vs the RFT-SFT reference (exploratory BH; Qwen 3.5 2B, GSM8K, n = 10552/cell). (a) Efficacy on the tuned language: on Sundanese, KTO and DPO (sigmoid) beat the reference; DiscoPop harms all four core languages, and both KTO and DPO (sigmoid) lose to the reference on Balinese. (b) English-side cost: all rows are BH-null, so no method shows a detectable change on English eval. Filled markers are BH-significant at 5%. Core rows sit under one 24-contrast family (12 efficacy + 12 English-cost); Banjarese (*) and Balinese each under their own 4-contrast family.

## F5_exposure_gsm8k

Untuned accuracy against bits per byte on FLORES devtest (Gemma 3 4B, GSM8K, n = 1319). Point size is fertility in tokens per word under the Gemma 3 4B tokenizer; color is translator chrF on FLORES (English, the source language, is the grey star; higher chrF is darker). Lower bits-per-byte tracks higher accuracy (Spearman -0.93, docs/baseline_report.md); the Javanese/Sundanese/Minangkabau cluster breaks strict monotonicity. Banjarese rides a provisional translator (chrF 45.4, results/baseline/flores_quality.md).

## F6_baseline_levels

Untuned GSM8K accuracy per language and base with Wilson 95% intervals (n = 1319). Faint connectors pair the two bases per language. Dotted and dashed lines mark the floor (0.15, the Minangkabau rule; the Indonesian 0.30 rule is not drawn) and ceiling (0.80) gates; English trips the ceiling on both bases.

## F7_discordance_gsm8k

Pair discordance: share of GSM8K items (n = 1319) where two languages disagree under untuned Gemma 3 4B. Higher discordance widens paired intervals and the minimum detectable effect.

## F8_contamination_did

Contamination diff-in-diff per language (untuned Gemma 3 4B, n ~ 240 solved pairs, two-level bootstrap 95% intervals unadjusted for multiplicity; inference by BH over 8 pairs). Near-zero rows (Indonesian, Javanese, Banjarese) mean the fresh-number drop is shared digit fragility, not English-specific memorization. Filled markers are BH-significant but floor/noise-confounded.

## F9_pro1_pipeline

Fresh-number pipeline per language as a funnel: kept counts flow down, drop reasons annotate the arrows (English counts shown; solved total ranges 233-239 across all nine languages including English). Items fail the question screen, the digit-parallel check, or the chain check before joining the solved set used in F8/T6.

## F10_recipe_dose_response

Full-solution SFT degrades GSM8K English at every tested dose (Qwen 3.5 2B, LoRA r16, 1000 rows; bootstrap 95%; y starts at 0.5). Dashed line: untuned base. More training is worse on each knob. The starred arm is the low-LR deviation (pinned LR 2e-4).

## F11_recipe_flips

Paired flips for recipe pilots: share of items the base got right that tuning broke vs share tuning fixed (group n under labels, so the medpool n = 250 arm is comparable to the GSM8K n = 1319 arms; the n = 50 answer-only pilot arm is in T7, not here). All rows run against tuning (McNemar p < 1e-14).

## F12_replicate_spread

Per-replicate tuned accuracy for every primary-family cell (Qwen 3.5 2B, GSM8K; 8 replicates of n = 1319 per cell, jittered). Black diamonds are cell means. The spread is run luck the two-level bootstrap in F2/F3 averages over; band-exceeding gaps (Minangkabau, Banjarese, Balinese, Sundanese pivot) clear it.

## F13_rft_coverage

RFT mining yield per language: kept traces (SFT) and preference pairs of 1000 sampled train rows, against the series coverage pins (SFT 350 rows, preference 300 rows). Red-edged bars fall below their pin: English pairs. English-tuned rows are parked from the method block.

## F14_tuned_levels

Tuned accuracy levels per language and tuning language (Qwen 3.5 2B, GSM8K, n = 10552/cell, two-level bootstrap 95%; y starts at 0.2). The family gaps in F2/F3 are differences between these levels: Minangkabau, Banjarese and Balinese natives stand clear above their anchors, Indonesian and Javanese levels overlap, and the Sundanese pivot stands above native. English has one marker (native tuning is English tuning).

## F15_medpool_m1_gate

Format gate on the second benchmark (medical multiple-choice, n = 250, 4 options, chance 0.25). Bars are choice accuracy with Wilson 95% intervals for the untuned base and six tuned runs across four training formats: answer-only SFT (no choices shown at train time), SFT on model-sampled correct traces, a letter-only control with choices shown, and SFT on 12B-teacher traces. Dashed line: untuned base (0.576); solid line: pre-registered gate bar (0.626). Every tuned run fails the gate; the trace-trained runs sit within noise of base (paired flips, McNemar n.s.), so the trace recipe that carries the math benchmark does not transfer to knowledge multiple-choice.


SOURCES: captions describe the paper/figures PNG/PDF pair of the same stem; each figure's data source is listed in paper/MANIFEST.md.
