# Tier-0 matrix report (s01c_language_medium gsm8k, primary base)

benchmark gsm8k; base primary; backend sft; replicates [1, 2, 3, 4, 5, 6, 7, 8]; TOST bound 3.0; draws 10000; seed 47

pooled with s01b_language_medium twins for replicates [0, 1, 2, 3] (r0 base cells ride the twin tree); series membership per cell is in provenance.json

| language | condition | replicates | n | accuracy | lo95 | hi95 | wilson_lo | wilson_hi |
|---|---|---|---|---|---|---|---|---|
| en | native | 8 | 10552 | 0.8019 | 0.7944 | 0.8095 | 0.7942 | 0.8094 |
| id | native | 8 | 10552 | 0.6871 | 0.6783 | 0.6958 | 0.6782 | 0.6959 |
| id | english_anchor | 8 | 10552 | 0.6956 | 0.6868 | 0.7043 | 0.6868 | 0.7043 |
| jv | native | 8 | 10552 | 0.2919 | 0.2833 | 0.3006 | 0.2833 | 0.3006 |
| jv | english_anchor | 8 | 10552 | 0.2882 | 0.2794 | 0.297 | 0.2796 | 0.2969 |
| jv | indonesian_anchor | 8 | 10552 | 0.2975 | 0.2887 | 0.3061 | 0.2888 | 0.3063 |
| su | native | 8 | 10552 | 0.2743 | 0.2659 | 0.2826 | 0.2658 | 0.2829 |
| su | english_anchor | 8 | 10552 | 0.2754 | 0.2668 | 0.2841 | 0.267 | 0.284 |
| su | indonesian_anchor | 8 | 10552 | 0.3005 | 0.2917 | 0.3091 | 0.2918 | 0.3093 |
| min | native | 8 | 10552 | 0.3666 | 0.3574 | 0.3759 | 0.3574 | 0.3758 |
| min | english_anchor | 8 | 10552 | 0.3008 | 0.2923 | 0.3095 | 0.2921 | 0.3096 |
| min | indonesian_anchor | 8 | 10552 | 0.3031 | 0.2943 | 0.3119 | 0.2944 | 0.3119 |

## Primary family (Holm per benchmark)

| benchmark | language | contrast | estimate | lo95 | hi95 | p_holm | difference | equivalence |
|---|---|---|---|---|---|---|---|---|
| gsm8k | id | Delta_en | 0.85 | -0.6 | 2.31 | 1.0 | not_different | equivalent |
| gsm8k | jv | Delta_en | -0.37 | -1.79 | 1.03 | 1.0 | not_different | equivalent |
| gsm8k | su | Delta_en | 0.11 | -1.33 | 1.58 | 1.0 | not_different | equivalent |
| gsm8k | min | Delta_en | -6.58 | -8.24 | -4.92 | 0.0 | different | different |
| gsm8k | jv | Delta_id | 0.56 | -0.82 | 1.9 | 1.0 | not_different | equivalent |
| gsm8k | su | Delta_id | 2.63 | 0.8 | 4.43 | 0.021 | different | different |
| gsm8k | min | Delta_id | -6.35 | -8.24 | -4.47 | 0.0 | different | different |

## Replicate rule (pooled native cells)

| s_r | df | s_r_lo | s_r_hi | q | n | k | paused |
|---|---|---|---|---|---|---|---|
| 1.109 | 35 | 0.899 | 1.447 | 0.275 | 1319 | 4 | False |

k=4 covers s_r interval upper bound 1.447
