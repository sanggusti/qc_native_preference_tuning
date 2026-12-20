# Tier-2 methods report (s01c_language_medium gsm8k, primary base)

benchmark gsm8k; methods ['dpo_sigmoid', 'kto']; method languages ['ban', 'bjn'] (parked trains none); replicates [1, 2, 3, 4, 5, 6, 7, 8]; draws 10000; seed 47; exploratory, one BH family per method language; separate from the tier-1 BH families (their verdicts stay committed)

tier-0 reference cells pooled with s01b_language_medium twins for replicates [0, 1, 2, 3]; series membership per cell is in provenance.json

## Method cells vs RFT-SFT reference

| language | condition | replicates | n | accuracy | lo95 | hi95 | wilson_lo | wilson_hi |
|---|---|---|---|---|---|---|---|---|
| ban | native_kto | 8 | 10552 | 0.2247 | 0.2167 | 0.2329 | 0.2168 | 0.2328 |
| bjn | native_kto | 8 | 10552 | 0.4207 | 0.4113 | 0.4303 | 0.4113 | 0.4301 |
| ban | native_dpo_sigmoid | 8 | 10552 | 0.2178 | 0.21 | 0.2255 | 0.21 | 0.2258 |
| bjn | native_dpo_sigmoid | 8 | 10552 | 0.3767 | 0.3675 | 0.3859 | 0.3675 | 0.386 |
| ban | native | 8 | 10552 | 0.2644 | 0.2559 | 0.2729 | 0.2561 | 0.2729 |
| bjn | native | 8 | 10552 | 0.4244 | 0.415 | 0.4339 | 0.415 | 0.4338 |

## Exploratory contrasts (BH)

one BH family per method language over 4 efficacy and 4 anchor-cost contrasts in total; raw p-values retained for audit

| label | estimate | lo95 | hi95 | p_raw | p_bh | family |
|---|---|---|---|---|---|---|
| kto-sft(ban) | -3.97 | -5.24 | -2.65 | <0.0001 | <0.0001 | exploratory (BH) |
| kto-sft(bjn) | -0.37 | -2.15 | 1.38 | 0.6920 | 0.6920 | exploratory (BH) |
| dpo_sigmoid-sft(ban) | -4.66 | -6.0 | -3.34 | <0.0001 | <0.0001 | exploratory (BH) |
| dpo_sigmoid-sft(bjn) | -4.77 | -6.43 | -3.18 | <0.0001 | <0.0001 | exploratory (BH) |
| en-cost:kto(ban) | -2.4 | -4.77 | -0.05 | 0.0468 | 0.0624 | exploratory (BH) |
| en-cost:kto(bjn) | 1.08 | -1.28 | 3.4 | 0.3794 | 0.5059 | exploratory (BH) |
| en-cost:dpo_sigmoid(ban) | 0.8 | -1.51 | 3.13 | 0.5072 | 0.5072 | exploratory (BH) |
| en-cost:dpo_sigmoid(bjn) | 1.07 | -1.21 | 3.5 | 0.3736 | 0.5059 | exploratory (BH) |