# S01 Baseline Report: untuned base models across 9 languages and 2 benchmarks

Date: 2026-12-02, pro1 addendum 2026-12-05. Status: complete for the primary and contrast bases; the 9 base_pro1 cells ran on the threaded v2 splits and the contamination DiD is computed (`results/pro1/did.md`); finetuned cells pending. Every number below traces to a committed table or figure under `results/baseline/` and `results/baseline-contrast/`, each with a provenance record over the 18 eval-log SHAs that produced it.

## 0. Takeaway

The untuned primary base (google/gemma-3-4b-it) is strongly exposure-ordered on both benchmarks, clears both floor gates with headroom, but trips the English ceiling flag on gsm8k (0.892 > 0.85), so English contrasts there will be ceiling-limited. The contrast base (meta-llama/Llama-3.2-3B-Instruct) preserves the ordering (Kendall tau 0.78 on gsm8k, p = 0.002; 0.54 on medpool, p = 0.046) at much lower regional levels. The paired primary-minus-contrast gap is positive in all 9 gsm8k languages (largest mid-exposure: jv +0.38, su +0.31) but compatible with zero in 6 of 9 medpool languages, with one reversal (llama beats gemma by 0.18 on English medpool): the E7 interaction is task-dependent, large on reasoning, negligible on knowledge retrieval. Measured pair discordance (q 0.16-0.68) widens the paired MDE to 3.1-6.4 points at n = 1319, against 3.4 planned at q = 0.2. The contamination DiD (2026-12-05 addendum) finds 30-35 point fresh-number drops in en, id, jv and bjn alike, so no English-specific memorization is detectable on high-resource languages; only the noisy ace/bug translations show significant DiDs, which floor and noise confounds explain as readily as transfer gating. Nothing in the baseline blocks the tier-0 finetunes.

## 1. What was run

Thirty-six base cells (2 bases × 9 languages × gsm8k 1319 + medpool 250, full test splits), zero-shot with the pinned decoding (temperature 0, max-tokens 2048), served one model at a time from Modal vLLM on a single capped A10G. Plus: Belebele id/jv/su probes (900 native items each), CPU covariates (fertility, NusaX similarity, reference audit), a Modal bits-per-byte job (9 × 2), and the FLORES calibration chrF recomputation. Wall spans: primary sweep 3.2h, contrast sweep 1.0h, bits sequential. Metered Modal spend $0.60 (batch jobs); serving estimated under ~$6 total including debugging cold starts (single-GPU bounds: $0.60/hr; the 6h server cap bounds any one deployment at $3.60).

## 2. Primary base levels

![Baseline accuracy with 95% intervals, gsm8k, primary base](../results/baseline/levels-gsm8k.png)

*Figure 1. B(L) on gsm8k, primary base, with item-bootstrap 95% intervals. Green dashes: floor gates (id 0.30, min 0.15); red dash: English ceiling (0.80); blue/orange: tier 0/2.*

| Language | Accuracy | 95% interval | Wilson interval |
|---|---|---|---|
| en | 0.892 | [0.875, 0.908] | [0.874, 0.907] |
| id | 0.806 | [0.785, 0.827] | [0.784, 0.826] |
| jv | 0.556 | [0.529, 0.582] | [0.529, 0.582] |
| su | 0.519 | [0.493, 0.547] | [0.492, 0.546] |
| min | 0.537 | [0.510, 0.564] | [0.510, 0.564] |
| ace | 0.250 | [0.227, 0.274] | [0.228, 0.274] |
| ban | 0.367 | [0.341, 0.393] | [0.341, 0.393] |
| bjn | 0.553 | [0.526, 0.579] | [0.526, 0.579] |
| bug | 0.230 | [0.209, 0.253] | [0.209, 0.254] |

*Table 1. gsm8k B(L), primary base, locale-tolerant scorer, n = 1319. Full table with both scorers: `results/baseline/baseline_table.md`.*

![Baseline accuracy with 95% intervals, medpool, primary base](../results/baseline/levels-medpool.png)

*Figure 2. B(L) on medpool, primary base. Gray dotted line: chance 0.25; red dash: ceiling.*

| Language | Accuracy | 95% interval | Wilson interval |
|---|---|---|---|
| en | 0.500 | [0.440, 0.560] | [0.439, 0.562] |
| id | 0.464 | [0.404, 0.528] | [0.403, 0.526] |
| jv | 0.440 | [0.380, 0.504] | [0.380, 0.502] |
| su | 0.376 | [0.316, 0.436] | [0.318, 0.438] |
| min | 0.440 | [0.380, 0.500] | [0.380, 0.502] |
| ace | 0.360 | [0.300, 0.420] | [0.303, 0.421] |
| ban | 0.384 | [0.324, 0.444] | [0.326, 0.446] |
| bjn | 0.392 | [0.332, 0.452] | [0.334, 0.454] |
| bug | 0.356 | [0.296, 0.416] | [0.299, 0.417] |

*Table 2. medpool B(L), primary base, choice scorer, n = 250. Every cell clears chance with daylight.*

## 3. Contrast base levels (E7 baseline)

![Baseline accuracy with 95% intervals, gsm8k, contrast base](../results/baseline-contrast/levels-gsm8k.png)

*Figure 3. B(L) on gsm8k, contrast base (llama-3.2-3B). Same panel design as Figure 1.*

| Benchmark | en | id | jv | su | min | ace | ban | bjn | bug |
|---|---|---|---|---|---|---|---|---|---|
| gsm8k | 0.812 | 0.626 | 0.180 | 0.213 | 0.300 | 0.154 | 0.199 | 0.373 | 0.144 |
| medpool | 0.680 | 0.444 | 0.388 | 0.452 | 0.400 | 0.376 | 0.076 | 0.356 | 0.212 |

*Table 3. Contrast B(L) point estimates (intervals in `results/baseline-contrast/baseline_table.md`).*

The ordering agrees with the primary base (Kendall tau 0.78 on gsm8k, p = 0.002; 0.54 on medpool, p = 0.046, n = 9 languages), but the levels collapse on regional gsm8k: jv/su fall to ~0.20 against the primary's ~0.53-0.56. That split, ordering-stable but level-sensitive, is the first E7 datum: the language ranking travels across bases while the gaps do not. The medpool-ban cell at 0.076 (19/250, Wilson [0.049, 0.116]) sits systematically below chance with valid parsed scores, the only such cell in all 36; section 7 returns to it.

![Baseline accuracy with 95% intervals, medpool, contrast base](../results/baseline-contrast/levels-medpool.png)

*Figure 4. B(L) on medpool, contrast base. Note ban below the chance line.*

## 4. Cross-model gaps (E7)

Paired primary-minus-contrast differences on shared items, item-bootstrap 95% intervals, n = 1319 (gsm8k) and 250 (medpool):

| Benchmark | en | id | jv | su | min | ace | ban | bjn | bug |
|---|---|---|---|---|---|---|---|---|---|
| gsm8k | +0.080 | +0.180 | +0.376 | +0.306 | +0.237 | +0.096 | +0.168 | +0.180 | +0.086 |
| 95% CI | [.058,.101] | [.153,.208] | [.347,.405] | [.276,.337] | [.206,.267] | [.071,.121] | [.140,.197] | [.149,.210] | [.062,.111] |
| medpool | -0.180 | +0.020 | +0.052 | -0.076 | +0.040 | -0.016 | +0.308 | +0.036 | +0.144 |
| 95% CI | [-.252,-.112] | [-.056,+.096] | [-.020,+.124] | [-.152,+.000] | [-.040,+.120] | [-.092,+.056] | [+.240,+.376] | [-.040,+.108] | [+.072,+.216] |

*Table 4. Paired accuracy gaps; bold reading: every gsm8k gap excludes zero, medpool gaps mostly cover it.*

Three things follow. First, the gsm8k gap is an inverted U over exposure: largest where the primary succeeds and the contrast base fails (jv, su, min), compressed at the top where both pass (en) and at the bottom where both fail (bug, ace). That is exactly what floor and ceiling effects predict, and it validates gating on them: measurable model differences live mid-range. Second, the interaction is task-dependent: reasoning gaps are large and systematic while knowledge-retrieval gaps are mostly noise, mirroring the crossed-designs consensus that transfer language matters little for knowledge and much for reasoning, here observed across bases at eval time rather than across tuning languages. Third, the English medpool reversal (llama +0.18 over gemma, CI far from zero) rules out any global "primary dominates" story: base quality is benchmark-specific, plausibly post-training mix (Llama 3.2's post-training vs Gemma 3's rebalancing) rather than language, and a single-benchmark base ranking would mislead #63. The ban gap (+0.308) is the 0.076 collapse seen from the other side.

![Baseline accuracy against exposure, gsm8k, contrast base](../results/baseline-contrast/exposure-gsm8k.png)

*Figure 5. Contrast exposure scatter: same monotone fall as the primary (Spearman -0.77 gsm8k, -0.83 medpool), compressed into the lower half by the weaker levels.*

![Output-language fidelity per eval language, contrast base](../results/baseline-contrast/fidelity.png)

*Figure 6. Contrast fidelity: near-total Indonesian leakage outside en/id, stronger than the primary's, consistent with the weaker regional levels.*

## 5. Gate decisions this report answers

- **Floor (id 0.30, min 0.15, gsm8k):** clears on both bases (primary id [0.784, 0.826], min [0.510, 0.564]; contrast id [0.599, 0.651], min [0.276, 0.326]). Verdicts: `results/baseline*/floor.md`.
- **Ceiling (en 0.80/0.85, gsm8k):** tripped on both bases (primary 0.892, contrast 0.812). English contrasts on gsm8k are ceiling-limited and must carry that label; headroom for detecting positive transfer there is 3-9 points, not 15+.
- **Base selection (#63 input):** the primary dominates every regional cell on both benchmarks (largest gap: jv gsm8k, 0.56 vs 0.18). The contrast base stays viable as an E7 control but is a weak vehicle for regional effects. Neither provisional id is on the managed catalogue, and Gemma-4-E4B-it (accessible, ungated) is recorded as a further candidate.
- **Power:** measured discordance replaces the q = 0.2 assumption. gsm8k pairs run q 0.16-0.68 (MDE 3.1-6.4 at n = 1319); the 5-point replicate target holds for q ≤ ~0.45 but not for the farthest pairs. medpool pairs run q 0.23-0.41 (MDE 8.5-11.4 at n = 250), confirming the amendment that tier-3 medpool contrasts are descriptive only. Full pair tables: `results/baseline*/pairs-{gsm8k,medpool}.md`.
- **Tier buys:** nothing in the baseline blocks tier-0 finetunes; the tier-1 contrast cells already ran early (eval-only, no finetune spend).

## 6. Exposure analysis

Accuracy falls monotonically with bits per byte on both bases and benchmarks (Spearman: gsm8k -0.93 primary / -0.77 contrast; medpool -0.85 / -0.83; all p < 0.02, n = 9), and with fertility (gsm8k primary -0.98). The two covariates are near-collinear here, so this section reports association, not attribution, exactly as the design frames covariates.

![Baseline accuracy against exposure, gsm8k](../results/baseline/exposure-gsm8k.png)

*Figure 7. Accuracy against bits per byte (primary base, FLORES devtest); point size is fertility, color is translator chrF. Per-benchmark panels for both bases are committed alongside.*

External anchors agree. Belebele (native passages, no project translation): id 0.741 [.712, .769], jv 0.568 [.535, .600], su 0.539 [.506, .571] on the primary base, exposure-ordered and far above chance; no published per-language figures exist for these checkpoints, so these stand as first measurements. Corpus context (MADLAD-400 clean characters, Kudugunta et al., 2023): Indonesian 148B vs Javanese 376M vs Sundanese 287M vs single-digit millions for min/ace/ban, a 400-650x cliff that predicts the measured ordering. Vendor lists concur in the negative: Llama 3.2 supports eight languages with no Indonesian (Meta, 2024), while Gemma 3 claims 140+ with rebalancing (Gemma Team, 2025). Fertility lands inside the premise band (id/en 1.27 tokens/word vs 1.2-1.6) and far below the Llama-2-era Komodo figures for Indonesian (2.9 vs 1.7 English), as expected across tokenizer generations (Owen et al., 2024).

## 7. Measurement validity

Six independent checks, all passing. **Row-count parity:** 18/18 primary and 18/18 contrast exports match their splits exactly (1319/250), canary present, mgsm 250/250 recoverable. **Scorer order:** strict never exceeds locale-tolerant on any cell; the paired gap is exactly zero in 8 of 9 gsm8k languages (ban: +1 item), so numeral conventions are not a confound here.

![Tolerant-minus-strict accuracy gap, gsm8k](../results/baseline/scorer-gap-gsm8k.png)

*Figure 8. Paired tolerant-minus-strict gaps with 95% intervals. Eight languages pin at zero; ban repairs one item.*

**Smoke consistency:** all 36 full cells fall inside their own 20-item smokes' Wilson intervals. **Published anchors:** gemma en gsm8k 0.892 matches an independent 89.2% lab figure for the same checkpoint (third-party harness, noted as approximate); llama en 0.812 zero-shot sits by Meta's 77.7 8-shot CoT figure (Meta, 2024) as expected given the harness gap. **Determinism:** the report regenerates byte-identically (proven across runs), and every number below was hand-rescored from the exports. **Discordance symmetry:** all four pair matrices are symmetric with zero diagonals by construction check.

![Output-language fidelity per eval language](../results/baseline/fidelity.png)

*Figure 9. Response language shares (target / Indonesian / other) on gsm8k, primary base.*

Two findings qualify the numbers rather than invalidating them. First, **responses mix Indonesian heavily**: whole-item top-1 GlotLID votes ind_Latn on most regional responses, including Javanese-dominant text verified by eye, so fidelity is reported as a target/pivot/other split. This reproduces the known GlotLID weakness on close relatives (Kargaran et al., 2023; the survey notes ind precision 0.724) and means output-language leakage is under-measured by top-1 labels, exactly the caveat the design pre-registered. Second, **medpool answer verbosity splits by language** (2 vs ~100 words), an instruction-following difference with no established cause; scores parse either way.

Contamination is the open threat: en gsm8k near 0.9 on both bases is consistent with heavy GSM8K pretraining exposure (GSM1k shows fresh-item drops; Zhang et al., 2024), and contamination crosses languages (Yao et al., 2024), so the English anchor may be inflated relative to translations the model never saw. The design answers this with the contamination DiD, now computed on the threaded v2 splits (2026-12-05, `results/pro1/did.md`): on solved items the English drop is 34 points but id/jv/bjn drop 30-35 points alongside it, so the DiD is near zero with wide intervals on high-resource languages (id +1.3, jv +3.0, bjn -0.4, all BH-null): the bulk of the drop is digit fragility common across languages, not English-specific memorization, and full cross-lingual transfer would look identical. Only ace (+21.0, p_BH .002) and bug (+18.1, p_BH .004) show significant DiDs, where noisy translations plausibly gate recognition-mediated transfer; floor and noise confounds cannot be separated there, so no causal claim is made. Until finetuned phases, no English-anchored claim is made beyond the ceiling flag. Relatedly, token caps can swing native-vs-English gaps by tens of points (Mind the Cap, 2026), which is why the 2048 cap is pinned and cap hits are reported (zero in all 36 base cells and all 9 pro1 cells).

## 8. Limitations and open items

- `-pro1` splits exist (threaded v2) and the contamination DiD is computed, but at n about 240 (paired MDE about 8 points) it detects only large differential effects; clean-subset comparisons still await human-verified subsets.
- No human review has run; translator quality rests on chrF floors plus the incident-6 bars, and translated benchmarks inherit translation error by construction (Artetxe et al., 2020; the MGSM-Rev2 and European-audit results say the same).
- bjn/bug translators are provisional (chrF 45.4/25.0; bug fails the floor), so tier-2 orderings carry translator uncertainty the blue covariates only partly absorb.
- Base cells are single-run by design (replicate 0); temp-0 greedy decoding is near-deterministic, but finetuned phases still need the replicate rule given documented seed variance (Dodge et al., 2020).
- No LLM judge anywhere in these numbers, per design; judged metrics stay secondary with fixed judges (the judge-bias literature is unambiguous that multilingual win rates are noisy).

## 9. Reproducibility

Serve: `QC_SERVE_MODEL_ID=<id> modal deploy pipeline/evals/serve_modal.py`, warm-check `/v1/models`, then `python -m pipeline.evals.run_cells series=s01_language_medium filter.condition={base,base_contrast} dry_run=false serve=true endpoints_json=...`. Analyze: `pipeline/evals/baseline_report.py` with `--lid-model`, `--covariates-dir`, `--with-mgsm`, `--flores-quality`. Code at the merge commits listed in the ledger; figures regenerate byte-identically; `results/baseline*/provenance.json` pins all 36 log SHAs. Per-cell wandb runs plus report runs carry the same numbers. No paid step beyond Modal A10G time (~4.5h wall across both sweeps plus debugging cold starts).

## 10. References

- Bandarkar et al., 2023. Belebele. ACL 2024. [arXiv:2308.16884](https://arxiv.org/abs/2308.16884)
- Cahyawijaya et al., 2024. Cendol. ACL 2024. [arXiv:2404.06138](https://arxiv.org/abs/2404.06138)
- Card et al., 2020. With Little Power Comes Great Responsibility. EMNLP 2020. [arXiv:2010.06595](https://arxiv.org/abs/2010.06595)
- Chen et al., 2023. MathOctopus. Findings of EMNLP 2024. [arXiv:2310.20246](https://arxiv.org/abs/2310.20246)
- Cobbe et al., 2021. Training Verifiers to Solve Math Word Problems (GSM8K). [arXiv:2110.14168](https://arxiv.org/abs/2110.14168)
- Dodge et al., 2020. Fine-Tuning Pretrained Language Models: Weight Initializations, Data Orders, and Early Stopping. [arXiv:2002.06305](https://arxiv.org/abs/2002.06305)
- Dou et al., 2025. Sailor2. [arXiv:2502.12982](https://arxiv.org/abs/2502.12982)
- Gemma Team, 2025. Gemma 3 Technical Report. [arXiv:2503.19786](https://arxiv.org/abs/2503.19786)
- Kargaran et al., 2023. GlotLID. Findings of EMNLP 2023. [arXiv:2310.16248](https://arxiv.org/abs/2310.16248)
- Kudugunta et al., 2023. MADLAD-400. NeurIPS 2023 D&B. [arXiv:2309.04662](https://arxiv.org/abs/2309.04662)
- Meta, 2024. Llama 3.2 model card. github.com/meta-llama/llama-models
- MGSM-Pro. [arXiv:2601.21225](https://arxiv.org/abs/2601.21225)
- MGSM-Rev2. [arXiv:2511.05162](https://arxiv.org/abs/2511.05162)
- Miller, 2024. Adding Error Bars to Evals. [arXiv:2411.00640](https://arxiv.org/abs/2411.00640)
- Mind the Cap. [arXiv:2608.04160](https://arxiv.org/abs/2608.04160)
- NLLB Team, 2022. No Language Left Behind (FLORES-200). [arXiv:2207.04672](https://arxiv.org/abs/2207.04672)
- Owen et al., 2024. Komodo. [arXiv:2403.09362](https://arxiv.org/abs/2403.09362)
- Quantifying the Impact of Translation Errors on Multilingual LLM Evaluation. ACL 2026. [arXiv:2605.24904](https://arxiv.org/abs/2605.24904)
- She et al., 2024. MAPO. ACL 2024. [arXiv:2401.06838](https://arxiv.org/abs/2401.06838)
- Shi et al., 2022. MGSM. ICLR 2023. [arXiv:2210.03057](https://arxiv.org/abs/2210.03057)
- Winata et al., 2023. NusaX. EACL 2023. [arXiv:2205.15960](https://arxiv.org/abs/2205.15960)
- Yao et al., 2024. Data Contamination Can Cross Language Barriers. EMNLP 2024. [arXiv:2406.13236](https://arxiv.org/abs/2406.13236)
- Zhang et al., 2024. GSM1k. NeurIPS 2024. [arXiv:2405.00332](https://arxiv.org/abs/2405.00332)
- Zhang et al., 2023. PLUG. ACL 2024. [arXiv:2311.08711](https://arxiv.org/abs/2311.08711)
- Zhu et al., 2024. Question Translation Training. Findings of ACL 2024. [arXiv:2401.07817](https://arxiv.org/abs/2401.07817)
