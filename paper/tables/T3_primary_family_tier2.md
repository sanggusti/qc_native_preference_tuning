# T3. Primary family with the tier-2 extensions (Holm-11)

Same design as T2 plus Banjarese (bjn) and Balinese (ban), one Holm family over 11 contrasts. Banjarese rides a provisional translator (chrF 45.4; docs/baseline_report.md limitations), so its rows are flagged and the tier-0 verdicts stay committed; Balinese joins as a full member (LID 0.93).

| Eval language | Comparison (pts; negative favors native) | Estimate | 95% CI | Holm p | Verdict |
|---|---|---|---|---|---|
| Indonesian (id) | English tuning minus native tuning | +0.85 | [-0.62, +2.28] | 1.000 | Equivalent (within 3 pts) |
| Javanese (jv) | English tuning minus native tuning | -0.37 | [-1.77, +1.02] | 1.000 | Equivalent (within 3 pts) |
| Sundanese (su) | English tuning minus native tuning | +0.11 | [-1.33, +1.56] | 1.000 | Equivalent (within 3 pts) |
| Minangkabau (min) | English tuning minus native tuning | -6.58 | [-8.21, -4.89] | <0.001 | Different |
| Balinese (ban) | English tuning minus native tuning | -5.85 | [-7.15, -4.52] | <0.001 | Different |
| Banjarese (bjn) (provisional translator) | English tuning minus native tuning | -5.46 | [-7.09, -3.85] | <0.001 | Different |
| Javanese (jv) | Indonesian-pivot tuning minus native tuning | +0.56 | [-0.84, +1.94] | 1.000 | Equivalent (within 3 pts) |
| Sundanese (su) | Indonesian-pivot tuning minus native tuning | +2.63 | [+0.82, +4.43] | 0.028 | Different |
| Minangkabau (min) | Indonesian-pivot tuning minus native tuning | -6.35 | [-8.19, -4.51] | <0.001 | Different |
| Balinese (ban) | Indonesian-pivot tuning minus native tuning | -5.00 | [-6.37, -3.64] | <0.001 | Different |
| Banjarese (bjn) (provisional translator) | Indonesian-pivot tuning minus native tuning | -3.53 | [-5.18, -1.88] | <0.001 | Different |

SOURCES: results/tier2/tier2.md:34-44 (family), results/tier2/tier2.md:7 (provisional flag). Shared-cell intervals differ in the last digits from T2: each report ran its own 10,000-draw bootstrap (seed 47); see the T2 note.
