# Tuned-checkpoint English regression and pro1-drop checks

series s01c_language_medium (+ s01b_language_medium r[1, 2, 3] twins); draws 10000; seed 47 (per-contrast label-stable).

Reg(L): English accuracy of the L-tuned checkpoint minus the English-native finetune (E4). Reg_B(L): minus the untuned base (single s01b r0 run). drop-DiD: tuned minus base in-language pro1 drop, positive = tuning memorized train numbers. Points; exploratory BH-6 per family. All base legs are Qwen (s01b/s01c); results/pro1/did.md used a Gemma s01 base, so its drops are not comparable row-for-row.

## English regression (Reg and Reg_B)

| language | Reg | 95% CI | p | p_bh | Reg_B | 95% CI_B | p_B | p_bh_B |
|---|---|---|---|---|---|---|---|---|
| id | -0.27 | [-1.73,+1.17] | 0.7236 | 0.7236 | +0.84 | [-1.59,+3.26] | 0.4954 | 0.4954 |
| jv | -2.38 | [-3.89,-0.86] | 0.0018 | 0.0022 | -1.26 | [-3.67,+1.19] | 0.3162 | 0.3794 |
| su | -3.33 | [-4.85,-1.84] | 0.0000 | 0.0000 | -2.21 | [-4.62,+0.26] | 0.0794 | 0.1588 |
| min | -4.29 | [-6.08,-2.54] | 0.0000 | 0.0000 | -3.17 | [-5.79,-0.55] | 0.0154 | 0.0924 |
| bjn | -2.72 | [-4.43,-1.05] | 0.0006 | 0.0009 | -1.60 | [-4.10,+1.00] | 0.2348 | 0.3522 |
| ban | -3.48 | [-4.95,-2.04] | 0.0000 | 0.0000 | -2.36 | [-4.79,+0.10] | 0.0576 | 0.1588 |

## Tuned-vs-base pro1 drop

| language | n | tuned drop | base drop | DiD | 95% CI | p | p_bh |
|---|---|---|---|---|---|---|---|
| id | 235 | +22.2 | +23.0 | -0.8 | [-9.9,+8.5] | 0.8602 | 0.8602 |
| jv | 237 | +14.7 | +12.7 | +2.1 | [-6.9,+11.1] | 0.6618 | 0.8602 |
| su | 237 | +11.3 | +13.1 | -1.7 | [-10.5,+7.2] | 0.7326 | 0.8602 |
| min | 236 | +14.6 | +18.6 | -4.0 | [-12.9,+5.0] | 0.3732 | 0.8602 |
| bjn | 235 | +17.4 | +15.3 | +2.1 | [-7.2,+11.4] | 0.6610 | 0.8602 |
| ban | 235 | +10.6 | +5.1 | +5.5 | [-3.0,+14.0] | 0.1940 | 0.8602 |

Smoke consistency (full native_pro1 cell inside its own smoke interval):

- id: PASS (full 0.653 vs smoke [0.433,0.819])
- jv: PASS (full 0.272 vs smoke [0.145,0.519])
- su: PASS (full 0.264 vs smoke [0.081,0.416])
- min: PASS (full 0.326 vs smoke [0.145,0.519])
- bjn: PASS (full 0.393 vs smoke [0.181,0.567])
- ban: PASS (full 0.262 vs smoke [0.181,0.567])
