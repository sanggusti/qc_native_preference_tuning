# T2. Primary family, pooled tier 0 (k = 8 replicates)

Finetuned Qwen 3.5 2B, GSM8K, n = 10552 per cell (8 x 1319). Estimates are accuracy-point differences of tuned checkpoints; intervals are two-level bootstrap 95%. One Holm family over 7 contrasts; equivalence bound 3 pts (TOST). Indonesian has no pivot contrast (pivot equals native there).

| Eval language | Comparison (pts; negative favors native) | Estimate | 95% CI | Holm p | Verdict |
|---|---|---|---|---|---|
| Indonesian (id) | English tuning minus native tuning | +0.85 | [-0.60, +2.31] | 1.000 | Equivalent (within 3 pts) |
| Javanese (jv) | English tuning minus native tuning | -0.37 | [-1.79, +1.03] | 1.000 | Equivalent (within 3 pts) |
| Sundanese (su) | English tuning minus native tuning | +0.11 | [-1.33, +1.58] | 1.000 | Equivalent (within 3 pts) |
| Minangkabau (min) | English tuning minus native tuning | -6.58 | [-8.24, -4.92] | <0.001 | Different |
| Javanese (jv) | Indonesian-pivot tuning minus native tuning | +0.56 | [-0.82, +1.90] | 1.000 | Equivalent (within 3 pts) |
| Sundanese (su) | Indonesian-pivot tuning minus native tuning | +2.63 | [+0.80, +4.43] | 0.021 | Different |
| Minangkabau (min) | Indonesian-pivot tuning minus native tuning | -6.35 | [-8.24, -4.47] | <0.001 | Different |

SOURCES: results/tier0_pooled/tier0.md:26-32. Replicate rule (pooled native cells): s_r 1.109 [0.899, 1.447]; the recomputation covers at k = 4 (results/tier0_pooled/tier0.md:34-40); k = 8 stands, the rule having applied once (results/tier2/tier2.md:46). Shared-cell intervals differ in the last digits from T3: each report ran its own 10,000-draw bootstrap (seed 47); only the Holm p-values update under Holm-11 (Sundanese pivot 0.021 -> 0.022).
