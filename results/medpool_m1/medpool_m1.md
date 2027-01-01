# Medpool M1 format gate: no training format clears the bar

Medpool-en choice accuracy (4 options, chance 0.25) for the untuned base and the four M1 training-format groups, all on Qwen 3.5 2B with the pinned LoRA recipe. Fixed/Broken count items the variant flips vs base (McNemar exact); the gate is criterion-1 accuracy >= 0.626 (base 0.576 + 0.05 MDE; criterion 1 in docs/benchmarks.md section 4, derivation in docs/recipe_report.md section 3); the base row is the ungated reference (ref). Train rows and losses are ledger constants (docs/experiments.md section 3).

| Variant | Train rows | Train loss | n | Hits | Accuracy | Wilson 95% | Fixed | Broken | McNemar p | Gate |
|---|---|---|---|---|---|---|---|---|---|---|
| base (untuned Qwen 3.5 2B) | 0 | - | 250 | 144 | 0.576 | [0.514,0.636] | 0 | 0 | 1 | ref |
| bare-target SFT r1 | 1000 | 0.810 | 250 | 31 | 0.124 | [0.089,0.171] | 7 | 120 | 1.1e-27 | FAIL |
| bare-target SFT r2 | 1000 | 0.820 | 250 | 35 | 0.140 | [0.102,0.188] | 10 | 119 | 7.9e-25 | FAIL |
| RFT-SFT r1 | 770 | 0.450 | 250 | 137 | 0.548 | [0.486,0.609] | 25 | 32 | 0.43 | FAIL |
| RFT-SFT r2 | 770 | 0.455 | 250 | 137 | 0.548 | [0.486,0.609] | 24 | 31 | 0.42 | FAIL |
| letter-only control | 1000 | 0.870 | 250 | 24 | 0.096 | [0.065,0.139] | 5 | 125 | 4.4e-31 | FAIL |
| 12B-teacher distillation | 894 | 0.607 | 250 | 146 | 0.584 | [0.522,0.643] | 36 | 34 | 0.9 | FAIL |

SOURCES: eval logs under logs/s01m_language_medium/medpool/en, logs/s01c_language_medium/medpool/en, logs/dev/medpool-en-letter-r1, logs/dev/medpool-en-teacher-r1 (fullest log per cell; SHAs in provenance.json).
