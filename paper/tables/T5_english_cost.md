# T5. English-side cost of preference methods

Same BH families as T4: accuracy change on English eval when the checkpoint is preference-tuned in the listed language. Intervals are per-contrast 95% (unadjusted for multiplicity); significance is by BH-adjusted p only. All 14 contrasts are BH-null: no method shows a detectable English cost.

| Tuned language | Comparison (pts; English eval) | Estimate | 95% CI | BH p | Significant (BH 5%) |
|---|---|---|---|---|---|
| Indonesian (id) | KTO, English-side change | +0.81 | [-1.56, +3.11] | 0.676 | No |
| Javanese (jv) | KTO, English-side change | +0.30 | [-2.03, +2.65] | 0.928 | No |
| Sundanese (su) | KTO, English-side change | +1.02 | [-1.35, +3.41] | 0.575 | No |
| Minangkabau (min) | KTO, English-side change | -2.04 | [-4.35, +0.36] | 0.183 | No |
| Indonesian (id) | DPO (sigmoid), English-side change | +1.53 | [-0.82, +3.94] | 0.339 | No |
| Javanese (jv) | DPO (sigmoid), English-side change | +1.58 | [-0.72, +3.95] | 0.318 | No |
| Sundanese (su) | DPO (sigmoid), English-side change | +2.03 | [-0.29, +4.39] | 0.183 | No |
| Minangkabau (min) | DPO (sigmoid), English-side change | +1.19 | [-1.21, +3.59] | 0.484 | No |
| Indonesian (id) | DPO (DiscoPop), English-side change | +0.24 | [-2.09, +2.61] | 0.928 | No |
| Javanese (jv) | DPO (DiscoPop), English-side change | -0.13 | [-2.52, +2.27] | 0.928 | No |
| Sundanese (su) | DPO (DiscoPop), English-side change | +0.21 | [-2.08, +2.62] | 0.928 | No |
| Minangkabau (min) | DPO (DiscoPop), English-side change | -0.15 | [-2.49, +2.22] | 0.928 | No |
| Banjarese (bjn) (provisional translator; separate BH family) | KTO, English-side change | +1.08 | [-1.24, +3.45] | 0.510 | No |
| Banjarese (bjn) (provisional translator; separate BH family) | DPO (sigmoid), English-side change | +1.07 | [-1.30, +3.41] | 0.510 | No |

SOURCES: results/tier1_discopop/tier1.md:49-60, results/tier2_methods/tier2_methods.md:23-24.
