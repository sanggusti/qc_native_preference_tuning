# T7. Recipe pilot: full-solution SFT harms, answer-only SFT collapses

Pilot cells on Qwen 3.5 2B (LoRA r16, 1000 rows). Approach A = full-solution SFT (preserves reasoning shape, still degrades at every dose); approach B = answer-only SFT (collapses). Medpool is 4-option choice (chance 0.25). Wilson intervals are in the source table and agree within 0.034 (n=50 row). The matrix stayed parked until native-style RFT traces repaired the recipe (docs/recipe_report.md). McNemar p-values keep the source scientific notation.

## Accuracy by run

| Run | Cell | n | Accuracy | Bootstrap 95% |
|---|---|---|---|---|
| Untuned base, English eval | GSM8K English | 1319 | 0.797 | [0.775, 0.819] |
| Full-solution SFT, English, 3 epochs | GSM8K English | 1319 | 0.577 | [0.550, 0.603] |
| Full-solution SFT, English, 1 epoch (deviation) | GSM8K English | 1319 | 0.682 | [0.657, 0.707] |
| Full-solution SFT, English, LR 5e-5, 3 epochs (deviation; pinned LR 2e-4) | GSM8K English | 1319 | 0.625 | [0.600, 0.651] |
| Answer-only SFT, English, 3 epochs (n=50 pilot) | GSM8K English | 50 | 0.100 | [0.020, 0.180] |
| Untuned base, Indonesian eval | GSM8K Indonesian | 1319 | 0.669 | [0.644, 0.694] |
| Full-solution SFT, Indonesian, 3 epochs | GSM8K Indonesian | 1319 | 0.552 | [0.525, 0.579] |
| Indonesian-tuned, English eval (regression check) | GSM8K English | 1319 | 0.663 | [0.638, 0.689] |
| Untuned base, medpool English | Medpool English | 250 | 0.576 | [0.516, 0.636] |
| Answer-only SFT (replicate 1), medpool English | Medpool English | 250 | 0.124 | [0.084, 0.168] |
| Answer-only SFT (replicate 2), medpool English | Medpool English | 250 | 0.140 | [0.100, 0.184] |

## Paired flips

| Comparison | n | Broke (first right, second wrong) | Fixed (first wrong, second right) | McNemar p |
|---|---|---|---|---|
| Untuned base, English eval vs Full-solution SFT, English, 3 epochs | 1319 | 369 | 79 | 7.3e-46 |
| Untuned base, English eval vs Full-solution SFT, English, 1 epoch (deviation) | 1319 | 240 | 89 | 3.7e-17 |
| Untuned base, English eval vs Full-solution SFT, English, LR 5e-5, 3 epochs (deviation; pinned LR 2e-4) | 1319 | 314 | 88 | 7.2e-31 |
| Untuned base, English eval vs Answer-only SFT, English, 3 epochs (n=50 pilot) | 50 | 38 | 1 | 1.5e-10 |
| Full-solution SFT, English, LR 5e-5, 3 epochs (deviation; pinned LR 2e-4) vs Full-solution SFT, English, 3 epochs (tuned vs tuned: LR ablation, not base harm) | 1319 | 212 | 148 | 0.00087 |
| Untuned base, Indonesian eval vs Full-solution SFT, Indonesian, 3 epochs | 1319 | 275 | 121 | 6.8e-15 |
| Untuned base, medpool English vs Answer-only SFT (replicate 1), medpool English | 250 | 120 | 7 | 1.1e-27 |
| Untuned base, medpool English vs Answer-only SFT (replicate 2), medpool English | 250 | 119 | 10 | 7.9e-25 |

SOURCES: results/recipe/recipe_table.md:3-13, results/recipe/flips.md:3-10. Arm definitions: docs/recipe_report.md sections 1-4 (approach A = full-solution, B = bare target; criterion bar 0.626).
