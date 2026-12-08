# Vertical slice report (S01b tier-0 en family)

| cell | n | accuracy | wilson_lo | wilson_hi | mean_words | cap_hit_share |
|---|---|---|---|---|---|---|
| native / en / r1 | 1319 | 0.8052 | 0.7829 | 0.8256 | 287.0 | 0.0 |
| native_pro1 / en / r1 | 1319 | 0.7498 | 0.7257 | 0.7724 | 318.6 | 0.0 |
| base / en | 1319 | 0.7908 | 0.768 | 0.8118 | 277.1 | 0.0 |
| base_pro1 / en | 1319 | 0.746 | 0.7218 | 0.7688 | 297.5 | 0.0 |

## Contrasts (accuracy points)

| contrast | estimate | lo95 | hi95 | p_value | n_shared |
|---|---|---|---|---|---|
| native minus base (en) | 1.44 | -1.59 | 4.55 | McNemar 0.2041 | 1319 |
| contamination DiD (en) | 1.06 | -3.49 | 5.61 | bootstrap 0.647 |  |

## Output language fidelity (share per GlotLID label)

| cell | eng_Latn | ita_Latn | zxx_Zmth |
|---|---|---|---|
| native / en / r1 | 0.566 | 0.001 | 0.433 |
| native_pro1 / en / r1 | 0.574 | 0.001 | 0.425 |
| base / en | 0.574 | 0.001 | 0.425 |
| base_pro1 / en | 0.591 | 0.0 | 0.409 |

Single replicate: the run level collapses to item resampling;
intervals are slice diagnostics, not matrix findings.
