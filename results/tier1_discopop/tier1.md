# Tier-1 report (s01c_language_medium gsm8k, primary/contrast bases)

benchmark gsm8k; methods ['dpo_discopop', 'dpo_sigmoid', 'kto']; method languages ['id', 'jv', 'su', 'min'] (parked trains ['en']); replicates [1, 2, 3, 4, 5, 6, 7, 8]; draws 10000; seed 47; exploratory family, one BH correction

tier-0 reference cells pooled with s01b_language_medium twins for replicates [0, 1, 2, 3]; series membership per cell is in provenance.json

unpurchased method arms (no checkpoints): english_anchor_dpo_discopop, english_anchor_dpo_sigmoid, english_anchor_kto

## Method cells vs RFT-SFT reference

| language | condition | replicates | n | accuracy | lo95 | hi95 | wilson_lo | wilson_hi |
|---|---|---|---|---|---|---|---|---|
| id | native_kto | 8 | 10552 | 0.6767 | 0.668 | 0.6857 | 0.6678 | 0.6856 |
| jv | native_kto | 8 | 10552 | 0.2781 | 0.2696 | 0.2865 | 0.2696 | 0.2867 |
| su | native_kto | 8 | 10552 | 0.3204 | 0.3116 | 0.3291 | 0.3116 | 0.3294 |
| min | native_kto | 8 | 10552 | 0.3327 | 0.3238 | 0.3417 | 0.3238 | 0.3418 |
| id | native_dpo_sigmoid | 8 | 10552 | 0.6899 | 0.6812 | 0.6987 | 0.681 | 0.6987 |
| jv | native_dpo_sigmoid | 8 | 10552 | 0.2706 | 0.2621 | 0.2791 | 0.2622 | 0.2791 |
| su | native_dpo_sigmoid | 8 | 10552 | 0.2923 | 0.2835 | 0.3008 | 0.2837 | 0.301 |
| min | native_dpo_sigmoid | 8 | 10552 | 0.3134 | 0.3046 | 0.3222 | 0.3046 | 0.3223 |
| id | native_dpo_discopop | 8 | 10552 | 0.6657 | 0.6567 | 0.6745 | 0.6566 | 0.6746 |
| jv | native_dpo_discopop | 8 | 10552 | 0.2349 | 0.2269 | 0.2429 | 0.2269 | 0.2431 |
| su | native_dpo_discopop | 8 | 10552 | 0.2494 | 0.2412 | 0.2577 | 0.2413 | 0.2578 |
| min | native_dpo_discopop | 8 | 10552 | 0.2829 | 0.2743 | 0.2916 | 0.2744 | 0.2916 |
| en | native | 8 | 10552 | 0.8019 | 0.7944 | 0.8095 | 0.7942 | 0.8094 |
| id | native | 8 | 10552 | 0.6871 | 0.6783 | 0.6958 | 0.6782 | 0.6959 |
| jv | native | 8 | 10552 | 0.2919 | 0.2833 | 0.3006 | 0.2833 | 0.3006 |
| su | native | 8 | 10552 | 0.2743 | 0.2659 | 0.2826 | 0.2658 | 0.2829 |
| min | native | 8 | 10552 | 0.3666 | 0.3574 | 0.3759 | 0.3574 | 0.3758 |

## Exploratory contrasts (BH)

one BH family over 12 efficacy and 12 anchor-cost contrasts; raw p-values retained for audit

| label | estimate | lo95 | hi95 | p_raw | p_bh | family |
|---|---|---|---|---|---|---|
| kto-sft(id) | -1.03 | -2.54 | 0.47 | 0.1876 | 0.3216 | exploratory (BH) |
| kto-sft(jv) | -1.38 | -2.79 | -0.02 | 0.0466 | 0.1118 | exploratory (BH) |
| kto-sft(su) | 4.62 | 3.13 | 6.12 | <0.0001 | <0.0001 | exploratory (BH) |
| kto-sft(min) | -3.38 | -5.11 | -1.66 | <0.0001 | <0.0001 | exploratory (BH) |
| dpo_sigmoid-sft(id) | 0.28 | -1.17 | 1.72 | 0.7112 | 0.8984 | exploratory (BH) |
| dpo_sigmoid-sft(jv) | -2.13 | -3.46 | -0.81 | 0.0010 | 0.0040 | exploratory (BH) |
| dpo_sigmoid-sft(su) | 1.8 | 0.38 | 3.26 | 0.0134 | 0.0357 | exploratory (BH) |
| dpo_sigmoid-sft(min) | -5.32 | -6.99 | -3.61 | <0.0001 | <0.0001 | exploratory (BH) |
| dpo_discopop-sft(id) | -2.14 | -3.63 | -0.69 | 0.0030 | 0.0096 | exploratory (BH) |
| dpo_discopop-sft(jv) | -5.7 | -6.98 | -4.43 | <0.0001 | <0.0001 | exploratory (BH) |
| dpo_discopop-sft(su) | -2.48 | -4.2 | -0.82 | 0.0032 | 0.0096 | exploratory (BH) |
| dpo_discopop-sft(min) | -8.37 | -10.01 | -6.69 | <0.0001 | <0.0001 | exploratory (BH) |
| en-cost:kto(id) | 0.81 | -1.56 | 3.11 | 0.5068 | 0.6757 | exploratory (BH) |
| en-cost:kto(jv) | 0.3 | -2.03 | 2.65 | 0.8100 | 0.9278 | exploratory (BH) |
| en-cost:kto(su) | 1.02 | -1.35 | 3.41 | 0.4074 | 0.5752 | exploratory (BH) |
| en-cost:kto(min) | -2.04 | -4.35 | 0.36 | 0.0914 | 0.1828 | exploratory (BH) |
| en-cost:dpo_sigmoid(id) | 1.53 | -0.82 | 3.94 | 0.2120 | 0.3392 | exploratory (BH) |
| en-cost:dpo_sigmoid(jv) | 1.58 | -0.72 | 3.95 | 0.1720 | 0.3175 | exploratory (BH) |
| en-cost:dpo_sigmoid(su) | 2.03 | -0.29 | 4.39 | 0.0856 | 0.1828 | exploratory (BH) |
| en-cost:dpo_sigmoid(min) | 1.19 | -1.21 | 3.59 | 0.3224 | 0.4836 | exploratory (BH) |
| en-cost:dpo_discopop(id) | 0.24 | -2.09 | 2.61 | 0.8544 | 0.9278 | exploratory (BH) |
| en-cost:dpo_discopop(jv) | -0.13 | -2.52 | 2.27 | 0.9278 | 0.9278 | exploratory (BH) |
| en-cost:dpo_discopop(su) | 0.21 | -2.08 | 2.62 | 0.8544 | 0.9278 | exploratory (BH) |
| en-cost:dpo_discopop(min) | -0.15 | -2.49 | 2.22 | 0.9024 | 0.9278 | exploratory (BH) |

## Contrast block

| language | condition | replicates | n | accuracy | lo95 | hi95 | wilson_lo | wilson_hi |
|---|---|---|---|---|---|---|---|---|
| en | native_contrast | 8 | 10552 | 0.7544 | 0.7461 | 0.7626 | 0.7461 | 0.7625 |
| id | native_contrast | 8 | 10552 | 0.6658 | 0.6568 | 0.6746 | 0.6568 | 0.6748 |
| jv | native_contrast | 8 | 10552 | 0.336 | 0.327 | 0.3451 | 0.327 | 0.345 |
| su | native_contrast | 8 | 10552 | 0.3209 | 0.3122 | 0.3297 | 0.312 | 0.3299 |
| min | native_contrast | 8 | 10552 | 0.3926 | 0.3831 | 0.4019 | 0.3834 | 0.402 |
| id | english_anchor_contrast | 8 | 10552 | 0.5955 | 0.5861 | 0.6047 | 0.5861 | 0.6049 |
| jv | english_anchor_contrast | 8 | 10552 | 0.2295 | 0.2216 | 0.2376 | 0.2216 | 0.2377 |
| su | english_anchor_contrast | 8 | 10552 | 0.2473 | 0.2394 | 0.2556 | 0.2392 | 0.2557 |
| min | english_anchor_contrast | 8 | 10552 | 0.2561 | 0.2477 | 0.2645 | 0.2478 | 0.2645 |
| en | base_contrast | 1 | 1319 | 0.8097 | 0.7885 | 0.8309 | 0.7876 | 0.83 |
| id | base_contrast | 1 | 1319 | 0.624 | 0.5982 | 0.6505 | 0.5975 | 0.6497 |
| jv | base_contrast | 1 | 1319 | 0.1865 | 0.1653 | 0.2077 | 0.1664 | 0.2084 |
| su | base_contrast | 1 | 1319 | 0.1986 | 0.1774 | 0.2206 | 0.178 | 0.221 |
| min | base_contrast | 1 | 1319 | 0.301 | 0.2767 | 0.326 | 0.2768 | 0.3263 |

## E7 sign/rank reading (10.4)

| gap | primary_estimate | p_holm | qualifies | contrast_sign |
|---|---|---|---|---|
| en-id | 11.49 | <0.0001 | True | 8.85 |
| en-jv | 51.0 | <0.0001 | True | 41.84 |
| en-su | 52.77 | <0.0001 | True | 43.35 |
| en-min | 43.54 | <0.0001 | True | 36.17 |
| id-jv | 39.52 | <0.0001 | True | 32.99 |
| id-su | 41.28 | <0.0001 | True | 34.5 |
| id-min | 32.05 | <0.0001 | True | 27.32 |
| jv-su | 1.76 | 0.0198 | True | 1.51 |
| jv-min | -7.47 | <0.0001 | True | -5.67 |
| su-min | -9.23 | <0.0001 | True | -7.17 |

E7 verdict: exposure-consistent (n_qualifying=10); language-level Kendall tau over the 5 cleared languages: 1.0 (10.4 bar 0.733 reads as at most 1 discordant of 10 pairs at this tier); sft_check: 0 cells (coincide with native en/id)
