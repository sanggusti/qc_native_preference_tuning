# T6. Contamination difference-in-differences (untuned Gemma 3 4B)

Per language pair on solved fresh-number items: [English drop] minus [language drop], where each drop is accuracy on original items minus accuracy on re-instantiated items. A positive DiD means English drops more (consistent with English-specific memorization); near-zero means the drop is shared digit fragility. Intervals are two-level bootstrap 95% (unadjusted for multiplicity); significance is by BH-adjusted p only, over 8 pairs. Acehnese/Buginese DiDs are significant but floor/noise-confounded, so no causal claim is made there.

| Eval language | Solved items (n) | English drop (pts) | Language drop (pts) | Diff-in-diff (pts) | 95% CI | BH p | Verdict |
|---|---|---|---|---|---|---|---|
| Indonesian (id) | 235 | +34.0 | +32.8 | +1.3 | [-8.9, +11.5] | 0.945 | Null (no English-specific memorization) |
| Javanese (jv) | 237 | +33.3 | +30.4 | +3.0 | [-8.0, +13.5] | 0.803 | Null (no English-specific memorization) |
| Sundanese (su) | 237 | +33.8 | +25.3 | +8.4 | [-3.0, +19.8] | 0.280 | Null (no English-specific memorization) |
| Minangkabau (min) | 236 | +34.3 | +28.4 | +5.9 | [-4.7, +17.4] | 0.465 | Null (no English-specific memorization) |
| Acehnese (ace) | 233 | +34.8 | +13.7 | +21.0 | [+10.3, +31.8] | 0.002 | Different (see caveat) |
| Balinese (ban) | 235 | +34.5 | +22.1 | +12.3 | [+1.3, +23.4] | 0.083 | Null (no English-specific memorization) |
| Banjarese (bjn) | 235 | +34.0 | +34.5 | -0.4 | [-11.5, +10.6] | 0.955 | Null (no English-specific memorization) |
| Buginese (bug) | 238 | +34.0 | +16.0 | +18.1 | [+8.0, +28.6] | 0.004 | Different (see caveat) |

SOURCES: results/pro1/did.md:7-14 (estimates), results/pro1/did.md:16-22 (method note), docs/baseline_report.md contamination section (interpretation). Base is the first-series primary (Gemma 3 4B): the analysis ran on the 2026-12-05 base_pro1 cells (full-split English 0.826, above the later Qwen primary's 0.797 baseline, so Qwen is excluded). Paired n ~ 240 detects only large effects (MDE ~8 pts pre-multiplicity; results/pro1/coverage.md:32); the reported inference is BH over 8 pairs.
