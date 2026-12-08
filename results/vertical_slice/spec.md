# Vertical slice spec (pre-registered 2026-12-07, before slice evals run)

One tier-0 cell family end to end through real pipeline code: planner
command, sft finetune, server cycle, run_cells eval, analysis driver,
one report page. No fan-out before this is green.

## Cells (all gsm8k, primary base, replicate 1 unless noted)

| Cell | Model | Purpose |
|---|---|---|
| native / en | sanggusti/gsm8k-en-s01b_language_medium-qwen35-2b-sft-r1 | tuned accuracy |
| native_pro1 / en | same checkpoint | contamination control |
| base / en | Qwen/Qwen3.5-2B | untuned reference |
| base_pro1 / en | Qwen/Qwen3.5-2B | untuned control reference |

## Contrasts (computed, not eyeballed)

1. Native effect: native minus base on en, Wilson intervals on each cell,
   McNemar exact on the paired items.
2. Contamination DiD: [native(en) minus native_pro1(en)] minus
   [base(en) minus base_pro1(en)] with the two-level bootstrap interval
   (one replicate: run level collapses to item resampling, noted as a
   slice limitation, not a finding).
3. Output covariates per cell from export.json: mean words, cap-hit share,
   GlotLID top-label distribution (lid_model_path wired by this slice).

## Figures (one page)

- Forest plot of contrast 1 and 2 with 95% intervals and the 3-point
  equivalence band (src/analysis/report.py forest_plot).
- Table: the four cells with n, accuracy, Wilson CI, mean words, cap hits.

## Green bar

Slice is green when: both checkpoints cycle with exact /v1/models
identity, all four cells pass the smoke gate, exports carry lid labels,
and this page renders from the analysis driver with no hand numbers.
Accuracy values themselves are not a gate (en native is expected near
base per the RFT pilot at 0.798 vs 0.797).
