# T10. Medpool-EN format gate: no training format clears the bar

Choice accuracy (4 options, chance 0.25) for the untuned base and the four training-format groups, all Qwen 3.5 2B with the pinned LoRA recipe. Answer-only SFT never shows the choices block at train time; the letter-only control does. Fixed/Broken count items the variant flips vs base (McNemar exact). The gate is the pre-registered criterion-1 bar 0.626 (base 0.576 + 0.05 MDE; criterion 1 in docs/benchmarks.md section 4, derivation in docs/recipe_report.md section 3); ref = ungated reference. Every tuned variant fails; the two trace-trained variants sit within noise of base, so second-benchmark finetunes stayed parked.

| Variant | Train rows | Train loss | n | Accuracy | Wilson 95% | Fixed | Broken | McNemar p | Gate |
|---|---|---|---|---|---|---|---|---|---|
| Untuned base | 0 | - | 250 | 0.576 | [0.514,0.636] | 0 | 0 | 1 | ref |
| Answer-only SFT (replicate 1) | 1000 | 0.810 | 250 | 0.124 | [0.089,0.171] | 7 | 120 | 1.1e-27 | FAIL |
| Answer-only SFT (replicate 2) | 1000 | 0.820 | 250 | 0.140 | [0.102,0.188] | 10 | 119 | 7.9e-25 | FAIL |
| RFT-SFT (replicate 1) | 770 | 0.450 | 250 | 0.548 | [0.486,0.609] | 25 | 32 | 0.43 | FAIL |
| RFT-SFT (replicate 2) | 770 | 0.455 | 250 | 0.548 | [0.486,0.609] | 24 | 31 | 0.42 | FAIL |
| Letter-only control (choices shown) | 1000 | 0.870 | 250 | 0.096 | [0.065,0.139] | 5 | 125 | 4.4e-31 | FAIL |
| Teacher-distilled SFT (12B traces) | 894 | 0.607 | 250 | 0.584 | [0.522,0.643] | 36 | 34 | 0.9 | FAIL |

SOURCES: results/medpool_m1/medpool_m1.md:5-13 (ladder rows). Train rows/losses are ledger constants cited there; the bar is docs/benchmarks.md section 4.
