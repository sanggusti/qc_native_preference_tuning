# Tier-0 matrix report (s01b_language_medium gsm8k, primary base)

benchmark gsm8k; base primary; backend sft; replicates [1, 2, 3]; TOST bound 3.0; draws 10000; seed 47

| language | condition | replicates | n | accuracy | lo95 | hi95 | wilson_lo | wilson_hi |
|---|---|---|---|---|---|---|---|---|
| en | native | 3 | 3957 | 0.795 | 0.7824 | 0.8074 | 0.7822 | 0.8073 |
| id | native | 3 | 3957 | 0.6808 | 0.6662 | 0.6955 | 0.6661 | 0.6952 |
| id | english_anchor | 3 | 3957 | 0.6975 | 0.6831 | 0.7117 | 0.683 | 0.7116 |
| jv | native | 3 | 3957 | 0.2889 | 0.2747 | 0.3028 | 0.2749 | 0.3032 |
| jv | english_anchor | 3 | 3957 | 0.2866 | 0.2727 | 0.3007 | 0.2727 | 0.3009 |
| jv | indonesian_anchor | 3 | 3957 | 0.2949 | 0.281 | 0.3093 | 0.2809 | 0.3093 |
| su | native | 3 | 3957 | 0.2724 | 0.2588 | 0.2861 | 0.2588 | 0.2865 |
| su | english_anchor | 3 | 3957 | 0.2729 | 0.2593 | 0.2866 | 0.2593 | 0.287 |
| su | indonesian_anchor | 3 | 3957 | 0.301 | 0.2868 | 0.3154 | 0.2869 | 0.3155 |
| min | native | 3 | 3957 | 0.3717 | 0.3566 | 0.3869 | 0.3568 | 0.3869 |
| min | english_anchor | 3 | 3957 | 0.3015 | 0.2876 | 0.3159 | 0.2874 | 0.316 |
| min | indonesian_anchor | 3 | 3957 | 0.2949 | 0.281 | 0.3091 | 0.2809 | 0.3093 |

## Primary family (Holm per benchmark)

| benchmark | language | contrast | estimate | lo95 | hi95 | p_holm | difference | equivalence |
|---|---|---|---|---|---|---|---|---|
| gsm8k | id | Delta_en | 1.67 | -0.45 | 3.82 | 0.5024 | not_different | undetermined |
| gsm8k | jv | Delta_en | -0.23 | -2.58 | 2.17 | 1.0 | not_different | equivalent |
| gsm8k | su | Delta_en | 0.05 | -2.78 | 2.93 | 1.0 | not_different | equivalent |
| gsm8k | min | Delta_en | -7.03 | -9.45 | -4.65 | 0.0 | different | different |
| gsm8k | jv | Delta_id | 0.61 | -1.62 | 2.86 | 1.0 | not_different | equivalent |
| gsm8k | su | Delta_id | 2.86 | 0.15 | 5.59 | 0.201 | not_different | different |
| gsm8k | min | Delta_id | -7.68 | -10.26 | -5.0 | 0.0 | different | different |

## Replicate rule (pooled native cells)

| s_r | df | s_r_lo | s_r_hi | q | n | k | paused |
|---|---|---|---|---|---|---|---|
| 1.19 | 10 | 0.832 | 2.089 | 0.275 | 1319 | 8 | False |

k=8 covers s_r interval upper bound 2.089
