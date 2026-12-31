# T8. English-side cost of native tuning and the tuned fresh-number check

Per tuned language: English accuracy of the language-tuned checkpoint minus the English-tuned checkpoint (points; negative means tuning elsewhere costs English), and minus the untuned base. Below: the tuned fresh-number drop (original minus re-instantiated items) against the base fresh-number drop on the same solved items; a positive diff-in-diff would mean tuning memorized train numbers. Intervals are two-level bootstrap 95% (unadjusted for multiplicity); significance is by BH-adjusted p only, one family of 6 per panel.

| Eval language | vs English-tuned (pts) | 95% CI | BH p | Verdict | vs untuned base (pts) | 95% CI (base) | BH p (base) | Verdict (base) |
|---|---|---|---|---|---|---|---|---|
| Indonesian (id) | -0.27 | [-1.73, +1.17] | 0.724 | No change | +0.84 | [-1.59, +3.26] | 0.495 | No change |
| Javanese (jv) | -2.38 | [-3.89, -0.86] | 0.002 | English drops | -1.26 | [-3.67, +1.19] | 0.379 | No change |
| Sundanese (su) | -3.33 | [-4.85, -1.84] | <0.001 | English drops | -2.21 | [-4.62, +0.26] | 0.159 | No change |
| Minangkabau (min) | -4.29 | [-6.08, -2.54] | <0.001 | English drops | -3.17 | [-5.79, -0.55] | 0.092 | No change |
| Banjarese (bjn) | -2.72 | [-4.43, -1.05] | <0.001 | English drops | -1.60 | [-4.10, +1.00] | 0.352 | No change |
| Balinese (ban) | -3.48 | [-4.95, -2.04] | <0.001 | English drops | -2.36 | [-4.79, +0.10] | 0.159 | No change |

| Eval language | Solved items (n) | Tuned fresh-number drop (pts) | Base fresh-number drop (pts) | Diff-in-diff (pts) | 95% CI | BH p | Verdict |
|---|---|---|---|---|---|---|---|
| Indonesian (id) | 235 | +22.2 | +23.0 | -0.8 | [-9.9, +8.5] | 0.860 | No memorization signal |
| Javanese (jv) | 237 | +14.7 | +12.7 | +2.1 | [-6.9, +11.1] | 0.860 | No memorization signal |
| Sundanese (su) | 237 | +11.3 | +13.1 | -1.7 | [-10.5, +7.2] | 0.860 | No memorization signal |
| Minangkabau (min) | 236 | +14.6 | +18.6 | -4.0 | [-12.9, +5.0] | 0.860 | No memorization signal |
| Banjarese (bjn) | 235 | +17.4 | +15.3 | +2.1 | [-7.2, +11.4] | 0.860 | No memorization signal |
| Balinese (ban) | 235 | +10.6 | +5.1 | +5.5 | [-3.0, +14.0] | 0.860 | No memorization signal |

SOURCES: results/tuned_checks/tuned_checks.md:9-16 (regression panel), results/tuned_checks/tuned_checks.md:20-27 (fresh-number panel). Twin-pooled replicates (tier-0 r1-r3 from the twin tree); untuned-base legs are the single Qwen base runs, so their run-level uncertainty collapses by construction. The symmetric tuned diff-in-diff needs tuned-on-English-fresh-number cells, which were never run; this table reports the computable half.
