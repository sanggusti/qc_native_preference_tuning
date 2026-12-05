# Contamination difference-in-differences (base models)

Per language pair on solved pro1 items (pairwise intersection):

| language | n | A(en) | A^pro1(en) | drop_en | A(L) | A^pro1(L) | drop_L | DiD | 95% CI | p | p_BH |
|---|---|---|---|---|---|---|---|---|---|---|---|
| id | 235 | 0.949 | 0.609 | +34.0 | 0.868 | 0.540 | +32.8 | +1.3 | [-8.9,+11.5] | 0.8266 | 0.9447 |
| jv | 237 | 0.949 | 0.616 | +33.3 | 0.730 | 0.426 | +30.4 | +3.0 | [-8.0,+13.5] | 0.6026 | 0.8035 |
| su | 237 | 0.949 | 0.612 | +33.8 | 0.637 | 0.384 | +25.3 | +8.4 | [-3.0,+19.8] | 0.1402 | 0.2804 |
| min | 236 | 0.949 | 0.606 | +34.3 | 0.631 | 0.347 | +28.4 | +5.9 | [-4.7,+17.4] | 0.2904 | 0.4646 |
| ace | 233 | 0.948 | 0.601 | +34.8 | 0.361 | 0.223 | +13.7 | +21.0 | [+10.3,+31.8] | 0.0002 | 0.0016 |
| ban | 235 | 0.949 | 0.604 | +34.5 | 0.494 | 0.272 | +22.1 | +12.3 | [+1.3,+23.4] | 0.0312 | 0.0832 |
| bjn | 235 | 0.949 | 0.609 | +34.0 | 0.719 | 0.374 | +34.5 | -0.4 | [-11.5,+10.6] | 0.9552 | 0.9552 |
| bug | 238 | 0.950 | 0.609 | +34.0 | 0.340 | 0.181 | +16.0 | +18.1 | [+8.0,+28.6] | 0.0010 | 0.0040 |

Drops and DiD in accuracy points. Intervals are two-level bootstrap
95% (10000 draws, seed 47) (methodology 10.5).
p_BH is the Benjamini-Hochberg value over the 8 pairs (exploratory).
Common-mode shifts (magnitude inflation, absurdity, digit fragility)
difference out of the DiD to first order; MGSM-Pro finds low-resource
languages more digit-fragile, which would bias the DiD downward as a
contamination bound.

Smoke consistency (full cell inside its own 20-item smoke interval):

- ace/base_pro1: PASS (full 0.228 vs smoke [0.081,0.416])
- ban/base_pro1: PASS (full 0.324 vs smoke [0.081,0.416])
- bjn/base_pro1: PASS (full 0.486 vs smoke [0.219,0.613])
- bug/base_pro1: PASS (full 0.202 vs smoke [0.052,0.360])
- en/base_pro1: PASS (full 0.826 vs smoke [0.584,0.919])
- id/base_pro1: PASS (full 0.751 vs smoke [0.531,0.888])
- jv/base_pro1: PASS (full 0.496 vs smoke [0.299,0.701])
- min/base_pro1: PASS (full 0.486 vs smoke [0.258,0.658])
- su/base_pro1: PASS (full 0.478 vs smoke [0.219,0.613])
