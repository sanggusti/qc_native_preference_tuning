# Balinese deviation-pilot report (s01c_language_medium gsm8k, primary base)

Deviation pilot: 1 finetune + 2 evals, r1 only, below-pin RFT data (315 traces / 269 pairs vs 0.35/0.3 pins on a 1000-row pool).
Model [sanggusti/dev-gsm8k-ban-rft-s01c-qwen35-2b-sft-r1](https://huggingface.co/sanggusti/dev-gsm8k-ban-rft-s01c-qwen35-2b-sft-r1) (Qwen3.5-2B, pilot/en evals 2026-12-16, base evals 2026-12-14, buy-B context).

Re-run: `uv run python -m pipeline.evals.ban_pilot_report --series s01c_language_medium --output-dir results/ban_pilot`

Verdict: pilot passes. RFT-SFT learns on Balinese (+8.42 paired points, item-significant) despite below-pin coverage; the ban matrix stays queued for a future buy once full-pin data exists.

## Estimates

Scorer `numeric_match_locale`; n=1319 shared items; draws 10000; seed 47.

| cell | n | accuracy | boot lo95 | boot hi95 | wilson lo | wilson hi |
|---|---|---|---|---|---|---|
| ban native_dev_pilot r1 | 1319 | 0.2669 (352 C) | 0.2434 | 0.2911 | 0.2437 | 0.2914 |
| ban base r0 | 1319 | 0.1827 (241 C) | 0.1622 | 0.2047 | 0.1628 | 0.2045 |
| en regression_dev_pilot-ban r1 | 1319 | 0.7763 (1024 C) | 0.7536 | 0.7983 | 0.7531 | 0.7980 |
| en base r0 (s01b twin) | 1319 | 0.7908 (1043 C) | 0.7688 | 0.8127 | 0.7680 | 0.8118 |

## Paired contrasts

Pilot minus base on 1319 shared items: +8.42 points, two-level bootstrap 95% [5.31, 11.52] (90% [5.76, 11.07]). Discord 191v80, q=0.2055, McNemar exact p=1.22e-11 (chi2=45.46, no continuity correction).

En regression minus en base on 1319 shared items: -1.44 points, 95% [-4.55, 1.74], discord 102v121, McNemar exact p=0.228 (not significant).

## Floor comparison

The ban base (0.1827) cleared the floor on 2026-12-14 above the 0.15 min bar (ledger row 135; `floor_cleared` amendment 2026-12-14). The pilot (0.2669) adds 8.42 paired points on the identical items at dataset rev `6ae1b537e47aa66d2a66ecf32568f08c23841e36`. The comparison is pilot vs the floor-clearing base, not vs the bar itself.

## English regression

Pilot-en (0.7763) sits 1.44 points below the s01b en base (0.7908, paired, n.s.) and 2.56 points below the twin-pooled en reference (0.8019 from `results/tier2/tier2.md`). Both gaps are soft and within single-replicate noise: no replicate interval exists at k=1, and the bjn sft en cost (-2.7 at k=8, ledger row 141) shows this scale of dip is ordinary. No en-cost verdict is estimable from one replicate.

## Single-replicate limits

- No s_r for ban: k=1 leaves run luck unmeasured. The item intervals above are strong, but the run-level interval is unavailable (the two-level bootstrap collapses to item resampling with one run).
- No equivalence verdict: TOST needs k>=3 bands per methodology 10.5.
- Outside the Holm-9 family: ban trains stay parked (`results/tier2/tier2.md` header), so no Delta_en/Delta_id estimate joins the primary family.
- No cross-language ranking involving ban: descriptive levels only.

## Provenance

Pilot .evals (2): `2026-12-16T02-59-54-00-00_translated-benchmark_bZZzFVysmZJwa3Ry5YaVoc.eval` success n=20; `2026-12-16T03-04-59-00-00_translated-benchmark_EWbEMiqfRNgTzcLZfoPdY4.eval` success n=1319.
Base .evals (2): `2026-12-14T02-34-16-00-00_translated-benchmark_QtLtaLSCAxP8dWMGL48iWY.eval` success n=20; `2026-12-14T02-35-04-00-00_translated-benchmark_kMJ6M3hXYn7EV8FFqd9vzb.eval` success n=1319.
En .evals (2): `2026-12-16T03-08-56-00-00_translated-benchmark_6hBP8QYDHCT4GVAKKYjxet.eval` success n=20; `2026-12-16T03-09-33-00-00_translated-benchmark_gaBxyuPeXpEDyo3QjzUamS.eval` success n=1319.
Pilot/en model `openai-api/qwenprobe/sanggusti/dev-gsm8k-ban-rft-s01c-qwen35-2b-sft-r1`; base model `openai-api/qwenprobe/Qwen/Qwen3.5-2B`; instruction_variant `native`; require_current_revision True.
Dataset revs (task_args, match `data/dataset_revisions.json`): ban `6ae1b537e47aa66d2a66ecf32568f08c23841e36`, en `7b1298efe5afe132bd211e535c3283228a66fc1a`; RFT pins `2236d5f90be2cebe8cb01f320b1fdff661b737fc` / `8b0e8a22ff52d6c79a6a8ecf17264bf51faa8e54`.
Local data shas: traces `f8772e1f`, pairs `cc2b5ad0`.
Series pins: sft min_coverage 0.35, pref min_coverage 0.3 (`configs/series/s01c_language_medium.yaml`).
Spend (from `data/modal_spend.json`, no new spend for this report): rft-gsm8k-ban A10G 4222.6s $0.7038; rft-gsm8k-ban-pairs A10G 4357.9s $0.7263; sft-gsm8k-ban-primary-r1 A100 323.7s $0.1798.
Full log paths + shas: `provenance.json` in this directory.

## What can and cannot be claimed

CAN: the pilot passes; RFT-SFT learns on Balinese despite 315/1000 coverage; the ban matrix is queued pending full-pin data.

CANNOT: a ban Delta_en/Delta_id estimate, an equivalence verdict, primary-family membership, an en-cost verdict, or any cross-language ranking involving ban.
