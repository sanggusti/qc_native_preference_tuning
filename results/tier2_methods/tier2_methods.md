# Tier-2 methods report (s01c_language_medium gsm8k, primary base)

benchmark gsm8k; methods ['dpo_sigmoid', 'kto']; method languages ['bjn'] (parked trains ['ban']); replicates [1, 2, 3, 4, 5, 6, 7, 8]; draws 10000; seed 47; exploratory family, one BH correction; separate from the tier-1 BH families (their verdicts stay committed)

tier-0 reference cells pooled with s01b_language_medium twins for replicates [0, 1, 2, 3]; series membership per cell is in provenance.json

## Method cells vs RFT-SFT reference

| language | condition | replicates | n | accuracy | lo95 | hi95 | wilson_lo | wilson_hi |
|---|---|---|---|---|---|---|---|---|
| bjn | native_kto | 8 | 10552 | 0.4207 | 0.4113 | 0.4303 | 0.4113 | 0.4301 |
| bjn | native_dpo_sigmoid | 8 | 10552 | 0.3767 | 0.3675 | 0.3859 | 0.3675 | 0.386 |
| bjn | native | 8 | 10552 | 0.4244 | 0.415 | 0.4339 | 0.415 | 0.4338 |

## Exploratory contrasts (BH)

one BH family over 2 efficacy and 2 anchor-cost contrasts; raw p-values retained for audit

| label | estimate | lo95 | hi95 | p_raw | p_bh | family |
|---|---|---|---|---|---|---|
| kto-sft(bjn) | -0.37 | -2.12 | 1.37 | 0.6978 | 0.6978 | exploratory (BH) |
| dpo_sigmoid-sft(bjn) | -4.77 | -6.45 | -3.15 | <0.0001 | <0.0001 | exploratory (BH) |
| en-cost:kto(bjn) | 1.08 | -1.24 | 3.45 | 0.3716 | 0.5099 | exploratory (BH) |
| en-cost:dpo_sigmoid(bjn) | 1.07 | -1.3 | 3.41 | 0.3824 | 0.5099 | exploratory (BH) |