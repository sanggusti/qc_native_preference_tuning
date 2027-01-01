# Reader glossary

Internal study term to paper-facing wording. Sign convention, stated
once: native-minus-anchor contrasts are negative when native tuning
wins; method-minus-reference contrasts are positive when the method
wins; English-cost contrasts are positive when the checkpoint gained
on English.

| Study term | Paper wording |
|---|---|
| native (condition) | Native tuning (finetuned on the eval language) |
| english_anchor | English tuning (finetuned on English) |
| indonesian_anchor | Indonesian-pivot tuning (finetuned on Indonesian) |
| Delta_en / Delta_id | English-tuning-minus-native / pivot-minus-native gap, in points |
| RFT-SFT / native traces | SFT on model-sampled native traces that reach the right answer |
| KTO-tuned / DPO (sigmoid) / DPO (DiscoPop) | Preference-tuned with KTO / DPO-sigmoid / DPO-DiscoPop |
| primary base (finetuned phases) | Qwen 3.5 2B (`Qwen/Qwen3.5-2B`) |
| contrast base | Llama 3.2 3B (`meta-llama/Llama-3.2-3B-Instruct`) |
| primary base (baseline sweep) | Gemma 3 4B (`google/gemma-3-4b-it`) |
| TOST bound 3.0 | Equivalence bound of 3 accuracy points |
| Holm / BH | Holm step-down (primary family) / Benjamini-Hochberg (exploratory) |
| E7 | Exposure-consistency check across the two bases |
| pro1 | Fresh-number re-instantiation of each test item |
| sft_check | Backend check (deferred: coincided with native English/Indonesian) |
| coverage pin | Minimum kept RFT rows for a language's matrix cells (SFT 0.35 / preference 0.30 of 1000 sampled train rows) |
| cell mean | Mean accuracy over a cell's 8 replicates (F12 black diamond) |
| RFT traces / RFT pairs | Kept correct traces (SFT input) / chosen-rejected pairs (preference-tuning input) |
| parked | Held out of a family or block until its gate clears |
| bare-target SFT (S01m) | Answer-only SFT (choices block never shown at train time) |
| M1 format gate | English-only training-format gate: a variant must reach 0.626 choice accuracy on medpool-en before any second-benchmark finetune |

Figure short forms (sanctioned; the long forms above read in text):
English-vs-native, Pivot-vs-native, KTO, DPO, SFT, RFT-SFT,
method block, main family, second base, exposure check,
contamination check, coverage pin, cell mean, RFT traces, RFT pairs,
reps (F1 box width; "8 replicates" in the caption).

One-liners: chrF = character-F overlap against the reference
translation (0-100); fertility = tokens per word under a named
tokenizer; bits per byte = negative log-likelihood per byte on
FLORES devtest (lower means the language is less surprising to the
model); RFT = rejection-sampled finetuning (keep traces that reach
the right answer); KTO/DPO = preference-tuning objectives (Kahneman-Tversky /
direct preference optimization); DiscoPop = a DPO variant penalizing
length exploitation; McNemar = paired test on flipped items;
Wilson = binomial interval for one cell; two-level bootstrap =
resample replicates then items; MDE = minimum detectable effect at
the pinned power; E7 verdict exposure-consistent = every qualifying
gap keeps its sign on the second base.

p-values: three decimals with a <0.001 floor; source-censored
<0.0001 kept verbatim; McNemar keeps source scientific notation.
Intervals are per-contrast 95% unless the table says otherwise;
significance is by the stated family correction only.

Internal terms (do NOT publish; mapped here for the drafter): S01 =
the frozen design record; S01m/S01a/S01b/S01c = executed series
(format falsification / recipe harm / k=3 precursor / k=8 main);
tier 0/1/2 = purchase stages (main family / methods+second base /
new languages); k = replicate count (8 in the main run); r1..r8 =
replicate ids; buy-A/B = scoped purchase batches; twin pool =
replicates 0-3 shared with the precursor series; s01c_language_medium
= the config series id. No shipped artifact carries these (the retired
T8 placeholder was the only exception, flagged INTERNAL).
